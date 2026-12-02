"""Shared graph state, citation sources and the conversation-history helper."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph.message import add_messages

Relevance = Literal["greeting", "out_of_scope", "referential", "independent"]
ViolationType = Literal["none", "prompt_injection", "command_injection", "obfuscation", "dos"]

SOURCES_MARKER = "\n\nSources:"


class Source(TypedDict):
    number: int  # footnote number shown in the answer
    section_path: str
    page_start: int
    page_end: int


class GraphState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # conversation, grows each turn
    question: str
    guardrail_status: Literal["safe", "blocked"]
    violation_type: ViolationType
    relevance: Relevance | None  # None when the guardrail blocked the message
    standalone_question: str
    documents: list[Document]
    answer: str
    sources: list[Source]
    found: bool


def is_blocked(message: AnyMessage) -> bool:
    return isinstance(message, AIMessage) and bool(message.additional_kwargs.get("blocked"))


def recent_history(messages: list[AnyMessage], limit: int) -> list[AnyMessage]:
    """Last `limit` messages without blocked turns, and without the sources block (noise for the LLM)."""
    kept: list[AnyMessage] = []
    for m in messages:
        if is_blocked(m):
            kept = kept[:-1]  # also drop the message that was blocked
            continue
        if isinstance(m, AIMessage) and SOURCES_MARKER in m.content:
            m = AIMessage(m.content.split(SOURCES_MARKER)[0])
        kept.append(m)
    return kept[-limit:] if limit else []
