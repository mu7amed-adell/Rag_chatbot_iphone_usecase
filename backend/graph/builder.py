"""LangGraph pipeline: guardrail → (security responder | context analyzer → (chitchat | RAG answer))."""

from __future__ import annotations

import os
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.graph.nodes.chitchat import make_chitchat_node
from backend.graph.nodes.context_analyzer import make_context_analyzer_node
from backend.graph.nodes.guardrail import make_guardrail_node
from backend.graph.nodes.rag_answer import make_rag_answer_node
from backend.graph.nodes.security_responder import security_responder
from backend.graph.state import GraphState
from backend.retrieval.reranker import FastEmbedReranker, get_reranker
from backend.retrieval.retriever import DenseRetriever, get_retriever
from backend.settings import PROJECT_ROOT, AppSettings, get_app_settings

GRAPH_PNG = PROJECT_ROOT / "assets" / "graph.png"


# --- conversation memory -------------------------------------------------------------


def get_checkpointer() -> InMemorySaver:
    """In-process memory: one container, sessions last while it runs (no database needed)."""
    return InMemorySaver()


def new_thread_id() -> str:
    return uuid.uuid4().hex


def thread_config(thread_id: str) -> RunnableConfig:
    # The metadata thread_id lets LangSmith group a conversation's turns into one thread.
    return {"configurable": {"thread_id": thread_id}, "metadata": {"thread_id": thread_id}, "run_name": "rag_turn"}


# --- chat model and tracing ------------------------------------------------------------


def get_llm(settings: AppSettings) -> ChatOpenAI:
    """Chat model on OpenRouter (OpenAI-compatible API)."""
    return ChatOpenAI(
        model=settings.chat_model,
        base_url=str(settings.openrouter_base_url),
        api_key=settings.openrouter_api_key.get_secret_value(),
        temperature=settings.chat_temperature,
        timeout=60,
        max_retries=2,
    )


def enable_tracing(settings: AppSettings) -> bool:
    """Expose the LangSmith settings to LangChain, which reads them only from the environment."""
    if not settings.langsmith_tracing:
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = str(settings.langsmith_endpoint).rstrip("/")
    return True


# --- routing ---------------------------------------------------------------------------


def route_guardrail(state: GraphState) -> Literal["security_responder", "context_analyzer"]:
    return "security_responder" if state["guardrail_status"] == "blocked" else "context_analyzer"


def route_context(state: GraphState) -> Literal["chitchat", "rag_answer"]:
    return "chitchat" if state["relevance"] in ("greeting", "out_of_scope") else "rag_answer"


# --- the graph ---------------------------------------------------------------------------


def build_graph(
    settings: AppSettings, retriever: DenseRetriever, reranker: FastEmbedReranker, llm: BaseChatModel, checkpointer=None
) -> CompiledStateGraph:
    history = settings.history_messages
    graph = StateGraph(GraphState)
    graph.add_node("guardrail", make_guardrail_node(llm))
    graph.add_node("security_responder", security_responder)
    graph.add_node("context_analyzer", make_context_analyzer_node(llm, history))
    graph.add_node("chitchat", make_chitchat_node(llm, history))
    graph.add_node(
        "rag_answer", make_rag_answer_node(llm, retriever, reranker, settings.rerank_min_score, history)
    )

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", route_guardrail)
    graph.add_conditional_edges("context_analyzer", route_context)
    graph.add_edge("security_responder", END)
    graph.add_edge("chitchat", END)
    graph.add_edge("rag_answer", END)
    return graph.compile(checkpointer=checkpointer)


@lru_cache(maxsize=1)
def get_graph() -> CompiledStateGraph:
    """Build once: loads both local models, connects to Qdrant and OpenRouter, keeps per-session memory."""
    settings = get_app_settings()
    enable_tracing(settings)
    return build_graph(
        settings, get_retriever(settings), get_reranker(settings), get_llm(settings), checkpointer=get_checkpointer()
    )


def ask(question: str, thread_id: str | None = None, graph: CompiledStateGraph | None = None) -> GraphState:
    """One turn of a conversation; reuse thread_id to continue it, omit it to start a new one."""
    config = thread_config(thread_id or new_thread_id())
    return (graph or get_graph()).invoke({"messages": [HumanMessage(question)]}, config)


def export_graph_png(graph: CompiledStateGraph, path: Path = GRAPH_PNG) -> bool:
    """Render the graph as a Mermaid PNG once; an existing file is kept."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(graph.get_graph().draw_mermaid_png())  # rendered by mermaid.ink: only node names are sent
    return True


if __name__ == "__main__":
    print(f"wrote {GRAPH_PNG}" if export_graph_png(get_graph()) else f"{GRAPH_PNG} already exists, kept")
