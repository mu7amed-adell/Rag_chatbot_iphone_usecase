"""LangGraph RAG pipeline: contextualize → retrieve → rerank → generate or refuse."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.graph.components.citations import format_sources, sources_from, verified_sources
from backend.graph.components.llm import get_llm
from backend.graph.components.memory import get_checkpointer, new_thread_id, recent_history, thread_config
from backend.graph.components.prompts import ANSWER_PROMPT, CONTEXTUALIZE_PROMPT, NOT_FOUND_REPLY, format_context
from backend.graph.components.state import GroundedAnswer, RAGState
from backend.graph.config import GraphSettings, get_graph_settings
from backend.retrieval.reranker import FastEmbedReranker, get_reranker
from backend.retrieval.retriever import DenseRetriever, get_retriever


def build_graph(
    settings: GraphSettings, retriever: DenseRetriever, reranker: FastEmbedReranker, llm: BaseChatModel, checkpointer=None
) -> CompiledStateGraph:
    answerer = ANSWER_PROMPT | llm.with_structured_output(GroundedAnswer)
    rewriter = CONTEXTUALIZE_PROMPT | llm

    def contextualize(state: RAGState) -> RAGState:
        question = state["messages"][-1].content
        history = recent_history(state["messages"][:-1], settings.history_messages)
        if not history:  # first turn: nothing to resolve, no LLM call
            return {"question": question, "standalone_question": question}
        rewritten = rewriter.invoke({"history": history, "question": question}).content.strip()
        return {"question": question, "standalone_question": rewritten or question}

    def retrieve(state: RAGState) -> RAGState:
        return {"documents": retriever.invoke(state["standalone_question"])}

    def rerank(state: RAGState) -> RAGState:
        return {"documents": list(reranker.compress_documents(state["documents"], state["standalone_question"]))}

    def route(state: RAGState) -> Literal["generate", "not_found"]:
        best = max((d.metadata["rerank_score"] for d in state["documents"]), default=0.0)
        return "generate" if best >= settings.rerank_min_score else "not_found"

    def generate(state: RAGState) -> RAGState:
        # Only excerpts that passed the threshold are shown to the model.
        docs = [d for d in state["documents"] if d.metadata["rerank_score"] >= settings.rerank_min_score]
        result: GroundedAnswer = answerer.invoke({"context": format_context(docs), "question": state["standalone_question"]})
        # Cite only excerpts backed by a verbatim quote; no verified quote means no grounded answer.
        sources = sources_from(docs, verified_sources(docs, result.evidence)) if result.found else []
        if not result.found or not result.answer.strip() or not sources:
            return not_found(state)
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


@lru_cache(maxsize=1)
def get_graph() -> CompiledStateGraph:
    """Build once: loads both local models, connects to Qdrant and OpenRouter, keeps per-session memory."""
    settings = get_graph_settings()
    return build_graph(
        settings, get_retriever(settings), get_reranker(settings), get_llm(settings), checkpointer=get_checkpointer()
    )


def ask(question: str, thread_id: str | None = None, graph: CompiledStateGraph | None = None) -> RAGState:
    """One turn of a conversation; reuse thread_id to continue it, omit it to start a new one."""
    config = thread_config(thread_id or new_thread_id())
    return (graph or get_graph()).invoke({"messages": [HumanMessage(question)]}, config)
