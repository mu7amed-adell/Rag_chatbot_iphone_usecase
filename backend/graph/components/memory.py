"""Conversation memory: a checkpointer that stores each session's state under its thread id."""

from __future__ import annotations

import uuid

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

SOURCES_MARKER = "\n\nSources:"


def get_checkpointer() -> InMemorySaver:
    """In-process memory: one container, sessions last while it runs (no database needed)."""
    return InMemorySaver()


def new_thread_id() -> str:
    return uuid.uuid4().hex


def thread_config(thread_id: str) -> RunnableConfig:
    # The metadata thread_id lets LangSmith group a conversation's turns into one thread.
    return {"configurable": {"thread_id": thread_id}, "metadata": {"thread_id": thread_id}, "run_name": "rag_turn"}


def recent_history(messages: list[AnyMessage], limit: int) -> list[AnyMessage]:
    """Last `limit` messages, with the sources block removed from answers: noise for rewriting."""
    trimmed = []
    for m in messages[-limit:] if limit else []:
        if isinstance(m, AIMessage) and SOURCES_MARKER in m.content:
            m = AIMessage(m.content.split(SOURCES_MARKER)[0])
        trimmed.append(m)
    return trimmed
