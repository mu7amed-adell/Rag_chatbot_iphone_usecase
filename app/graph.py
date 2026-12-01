"""LangGraph RAG pipeline: contextualize → retrieve → rerank → generate or refuse."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from app.config import AppSettings, get_settings
from app.prompts import ANSWER_PROMPT, CONTEXTUALIZE_PROMPT, NOT_FOUND_REPLY
from app.reranker import FastEmbedReranker, get_reranker
from app.retriever import DenseRetriever, get_retriever


class Evidence(BaseModel):
    source: int = Field(description="Number of the excerpt the quote is copied from.")
    quote: str = Field(description="Sentence copied word for word from that excerpt.")


class GroundedAnswer(BaseModel):
    """Structured LLM output. Fields are generated in order: evidence first, then the answer built on it."""

    evidence: list[Evidence] = Field(description="Exact quotes from the excerpts that answer the question.")
    found: bool = Field(description="True only if the quotes answer the question.")
    answer: str = Field(description="The answer, using only what the quotes say. Empty if found is false.")


class Source(TypedDict):
    section_path: str
    page_start: int
    page_end: int


class RAGState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # conversation, grows each turn
    question: str
    standalone_question: str
    documents: list[Document]
    answer: str
    sources: list[Source]
    found: bool


def _format_context(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        pages = f"p. {m['page_start']}" + (f"-{m['page_end']}" if m["page_end"] != m["page_start"] else "")
        parts.append(f"[{i}] ({m['section_path']}, {pages})\n{d.page_content}")
    return "\n\n".join(parts)


_TYPOGRAPHY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-", "–": "-"})


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_TYPOGRAPHY)).strip().strip(".").lower()


def _verified_sources(docs: list[Document], evidence: list[Evidence]) -> list[int]:
    """Excerpt numbers whose quote really appears in that excerpt; unverifiable quotes are dropped."""
    ok = []
    for e in evidence:
        quote = _normalise(e.quote)
        if 1 <= e.source <= len(docs) and len(quote) >= 10 and quote in _normalise(docs[e.source - 1].page_content):
            ok.append(e.source)
    return ok


def _sources(docs: list[Document], cited: list[int]) -> list[Source]:
    """Citations come from chunk metadata, so pages and sections cannot be invented."""
    seen, sources = set(), []
    for n in cited:
        m = docs[n - 1].metadata
        key = (m["section_path"], m["page_start"], m["page_end"])
        if key not in seen:
            seen.add(key)
            sources.append(Source(section_path=m["section_path"], page_start=m["page_start"], page_end=m["page_end"]))
    return sorted(sources, key=lambda s: (s["page_start"], s["section_path"]))


def format_sources(sources: list[Source]) -> str:
    lines = []
    for s in sources:
        pages = f"p. {s['page_start']}" if s["page_start"] == s["page_end"] else f"pp. {s['page_start']}-{s['page_end']}"
        lines.append(f"- {pages} — {s['section_path']}")
    return "Sources:\n" + "\n".join(lines)


def build_graph(
    settings: AppSettings, retriever: DenseRetriever, reranker: FastEmbedReranker, llm: BaseChatModel, checkpointer=None
) -> CompiledStateGraph:
    answerer = ANSWER_PROMPT | llm.with_structured_output(GroundedAnswer)
    rewriter = CONTEXTUALIZE_PROMPT | llm

    def contextualize(state: RAGState) -> RAGState:
        question = state["messages"][-1].content
        history = state["messages"][:-1]
        if not history:  # first turn: nothing to resolve, no LLM call
            return {"question": question, "standalone_question": question}
        rewritten = rewriter.invoke({"history": history, "question": question}).content.strip()
        return {"question": question, "standalone_question": rewritten or question}

    def retrieve(state: RAGState) -> RAGState:
        return {"documents": retriever.invoke(state["standalone_question"])}

    def rerank(state: RAGState) -> RAGState:
        return {"documents": list(reranker.compress_documents(state["documents"], state["standalone_question"]))}

    def route(state: RAGState) -> Literal["generate", "not_found"]:
        docs = state["documents"]
        best = max((d.metadata["rerank_score"] for d in docs), default=0.0)
        return "generate" if best >= settings.rerank_min_score else "not_found"

    def generate(state: RAGState) -> RAGState:
        # Only excerpts that passed the threshold are shown to the model.
        docs = [d for d in state["documents"] if d.metadata["rerank_score"] >= settings.rerank_min_score]
        result: GroundedAnswer = answerer.invoke(
            {"context": _format_context(docs), "question": state["standalone_question"]}
        )
        # Cite only excerpts backed by a verbatim quote; no verified quote means no grounded answer.
        sources = _sources(docs, _verified_sources(docs, result.evidence)) if result.found else []
        if not result.found or not result.answer.strip() or not sources:
            return {"found": False, "answer": NOT_FOUND_REPLY, "sources": [], "messages": [AIMessage(NOT_FOUND_REPLY)]}
        reply = f"{result.answer.strip()}\n\n{format_sources(sources)}"
        return {"found": True, "answer": result.answer.strip(), "sources": sources, "messages": [AIMessage(reply)]}

    def not_found(state: RAGState) -> RAGState:
        return {"found": False, "answer": NOT_FOUND_REPLY, "sources": [], "messages": [AIMessage(NOT_FOUND_REPLY)]}

    graph = StateGraph(RAGState)
    graph.add_node("contextualize", contextualize)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rerank", rerank)
    graph.add_node("generate", generate)
    graph.add_node("not_found", not_found)

    graph.add_edge(START, "contextualize")
    graph.add_edge("contextualize", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_conditional_edges("rerank", route)
    graph.add_edge("generate", END)
    graph.add_edge("not_found", END)
    return graph.compile(checkpointer=checkpointer)


def get_llm(settings: AppSettings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.chat_model,
        base_url=str(settings.openrouter_base_url),
        api_key=settings.openrouter_api_key.get_secret_value(),
        temperature=settings.chat_temperature,
        timeout=60,
        max_retries=2,
    )


@lru_cache(maxsize=1)
def get_graph() -> CompiledStateGraph:
    """Build once: loads both local models and connects to Qdrant and OpenRouter."""
    settings = get_settings()
    return build_graph(settings, get_retriever(settings), get_reranker(settings), get_llm(settings))


def ask(question: str, graph: CompiledStateGraph | None = None) -> RAGState:
    return (graph or get_graph()).invoke({"messages": [HumanMessage(question)]})
