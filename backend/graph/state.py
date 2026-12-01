"""Data shapes flowing through the graph: the state, the LLM's structured output and citations."""

from __future__ import annotations

import re
from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

QueryType = Literal["greeting", "out_of_scope", "dependent", "independent"]


class QueryAnalysis(BaseModel):
    """Structured output of the query classifier. refers_to is generated first, like evidence before an answer."""

    refers_to: str = Field(
        default="nothing",
        description="Words copied exactly from the earlier conversation that the latest message refers to "
        "(e.g. the feature an 'it' stands for). Use 'nothing' if the message names its own subject "
        "or there is no earlier conversation.",
    )
    query_type: QueryType = Field(description="Exactly one of: greeting, out_of_scope, dependent, independent.")

    def resolved_type(self, history: list[AnyMessage]) -> QueryType:
        """Questions are dependent if the model says so or its refers_to really appears in the history."""
        if self.query_type not in ("dependent", "independent"):
            return self.query_type
        if not history:
            return "independent"  # nothing earlier to depend on
        ref = re.sub(r"^(the|a|an) ", "", self.refers_to.strip().strip(".").lower())
        quoted = ref not in ("", "nothing", "none") and ref in " ".join(str(m.content).lower() for m in history)
        return "dependent" if self.query_type == "dependent" or quoted else "independent"


class Evidence(BaseModel):
    source: int = Field(description="Number of the excerpt the quote is copied from.")
    quote: str = Field(description="Sentence copied word for word from that excerpt.")


class GroundedAnswer(BaseModel):
    """Structured LLM output. Fields are generated in order: evidence first, then the answer built on it."""

    evidence: list[Evidence] = Field(description="Exact quotes from the excerpts that answer the question.")
    # Written before the answer, so a gap between the question and the quotes is noticed before saying "yes".
    not_stated: str = Field(
        description="What the question asks that the quotes do not state word for word (a different feature, "
        "a missing detail), or an empty string if the quotes state all of it."
    )
    found: bool = Field(description="True only if the quotes answer the question.")
    answer: str = Field(
        description="A helpful reply in your own words, stating only facts the quotes support. Empty if found is false."
    )


class Source(TypedDict):
    number: int  # footnote number shown in the answer
    section_path: str
    page_start: int
    page_end: int


class RAGState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # conversation, grows each turn
    question: str
    query_type: QueryType
    standalone_question: str
    documents: list[Document]
    answer: str
    sources: list[Source]
    found: bool
