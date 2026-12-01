"""LangGraph RAG pipeline: classify → (direct reply | [contextualize →] retrieve → rerank → generate or not found)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.graph.components.citations import Footnotes, format_sources, verified_sources
from backend.graph.components.llm import get_llm
from backend.graph.components.memory import get_checkpointer, new_thread_id, recent_history, thread_config
from backend.graph.components.prompts import (
    ANSWER_PROMPT,
    CLASSIFY_PROMPT,
    CONTEXTUALIZE_PROMPT,
    REPLY_PROMPT,
    REPLY_SITUATIONS,
    format_context,
)
from backend.graph.components.tracing import enable_tracing
from backend.graph.components.state import Evidence, GroundedAnswer, QueryAnalysis, RAGState
from backend.graph.config import GraphSettings, get_graph_settings
from backend.retrieval.reranker import FastEmbedReranker, get_reranker
from backend.retrieval.retriever import DenseRetriever, get_retriever


def build_graph(
    settings: GraphSettings, retriever: DenseRetriever, reranker: FastEmbedReranker, llm: BaseChatModel, checkpointer=None
) -> CompiledStateGraph:
    # A JSON-schema dict (not the Pydantic class) makes the output stream as growing partial dicts. Strict mode
    # keeps the schema's field order; without it the model wrote `found` before looking at the evidence.
    answerer = ANSWER_PROMPT | llm.with_structured_output(
        GroundedAnswer.model_json_schema(), method="json_schema", strict=True
    )
    rewriter = CONTEXTUALIZE_PROMPT | llm
    classifier = CLASSIFY_PROMPT | llm.with_structured_output(QueryAnalysis)
    replier = REPLY_PROMPT | llm

    def _history(state: RAGState) -> list:
        return recent_history(state["messages"][:-1], settings.history_messages)

    def _stream_reply(state: RAGState, situation: str) -> str:
        """Generate a reply that answers nothing (greeting, out of scope, not found), streamed like answers."""
        write, text = get_stream_writer(), ""
        inputs = {"situation_name": situation, "situation": REPLY_SITUATIONS[situation],
                  "history": _history(state), "question": state.get("standalone_question") or state["question"]}
        for chunk in replier.stream(inputs):
            if chunk.content:
                write({"answer_delta": chunk.content})
                text += chunk.content
        return text.strip()

    def classify_query(state: RAGState) -> RAGState:
        question = state["messages"][-1].content
        history = _history(state)
        query_type = classifier.invoke({"history": history, "question": question}).resolved_type(history)
        return {"question": question, "query_type": query_type, "standalone_question": question}

    def route_query(state: RAGState) -> Literal["direct_reply", "contextualize", "retrieve"]:
        query_type = state["query_type"]
        if query_type in ("greeting", "out_of_scope"):
            return "direct_reply"
        return "contextualize" if query_type == "dependent" else "retrieve"

    def direct_reply(state: RAGState) -> RAGState:
        reply = _stream_reply(state, state["query_type"])
        # Memory keeps state between turns: clear the previous turn's search results.
        return {"found": False, "answer": reply, "documents": [], "sources": [], "messages": [AIMessage(reply)]}

    def contextualize(state: RAGState) -> RAGState:
        rewritten = rewriter.invoke({"history": _history(state), "question": state["question"]}).content.strip()
        return {"standalone_question": rewritten or state["question"]}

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
        write = get_stream_writer()
        partial: dict = {}
        notes: Footnotes | None = None
        checked, received, shown = False, "", ""
        for partial in answerer.stream({"context": format_context(docs), "question": state["standalone_question"]}):
            if "answer" not in partial:
                continue
            if not checked:
                # Evidence and found are complete once the answer starts: check them before showing anything.
                checked = True
                evidence = [Evidence(**e) for e in partial.get("evidence", []) if {"source", "quote"} <= e.keys()]
                verified = verified_sources(docs, evidence) if partial.get("found") else []
                notes = Footnotes(docs, verified) if verified else None
            if notes:
                piece = notes.feed(partial["answer"][len(received):])
                received = partial["answer"]
                if piece:
                    write({"answer_delta": piece})
                    shown += piece
        result = GroundedAnswer.model_validate(partial)
        # No verified quote means no grounded answer.
        if not notes or not result.found or not result.answer.strip():
            return not_found(state)
        if tail := notes.finish():
            write({"answer_delta": tail})
            shown += tail
        answer = shown.strip()
        reply = f"{answer}\n\n{format_sources(notes.sources)}"
        return {"found": True, "answer": answer, "sources": notes.sources, "messages": [AIMessage(reply)]}

    def not_found(state: RAGState) -> RAGState:
        reply = _stream_reply(state, "not_found")
        return {"found": False, "answer": reply, "sources": [], "messages": [AIMessage(reply)]}

    graph = StateGraph(RAGState)
    graph.add_node("classify_query", classify_query)
    graph.add_node("direct_reply", direct_reply)
    graph.add_node("contextualize", contextualize)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rerank", rerank)
    graph.add_node("generate", generate)
    graph.add_node("not_found", not_found)

    graph.add_edge(START, "classify_query")
    graph.add_conditional_edges("classify_query", route_query)
    graph.add_edge("direct_reply", END)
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
    enable_tracing(settings)
    return build_graph(
        settings, get_retriever(settings), get_reranker(settings), get_llm(settings), checkpointer=get_checkpointer()
    )


def ask(question: str, thread_id: str | None = None, graph: CompiledStateGraph | None = None) -> RAGState:
    """One turn of a conversation; reuse thread_id to continue it, omit it to start a new one."""
    config = thread_config(thread_id or new_thread_id())
    return (graph or get_graph()).invoke({"messages": [HumanMessage(question)]}, config)
