"""Data shapes flowing through the graph: the state, the LLM's structured output and citations."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

class Evidence(BaseModel):
    source: int = Field(description="Number of the excerpt the quote is copied from.")
    quote: str = Field(description="Sentence copied word for word from that excerpt.")


class GroundedAnswer(BaseModel):
    """Structured LLM output. Fields are generated in order: evidence first, then the answer built on it."""

    evidence: list[Evidence] = Field(description="Exact quotes from the excerpts that answer the question.")
    found: bool = Field(description="True only if the quotes answer the question.")
    answer: str = Field(description="The answer, using only what the quotes say. Empty if found is false.")


class Source(TypedDict):
    number: int  # footnote number shown in the answer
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
