"""RAG answer node: dense search, cross-encoder re-rank, then a grounded answer with verified citations."""

from __future__ import annotations

from typing import Callable

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field

from backend.graph.citations import Footnotes, format_sources, verified_sources
from backend.graph.nodes.chitchat import make_replier, stream_reply
from backend.graph.state import GraphState, recent_history
from backend.retrieval.reranker import FastEmbedReranker
from backend.retrieval.retriever import DenseRetriever

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant for the iPhone User Guide (iOS 7.1). The numbered excerpts "
            "below are your ONLY source of facts. Work in two steps.\n"
            "Step 1, evidence: copy, word for word, the sentences from the excerpts that you rely on, "
            "each with its excerpt number. These quotes are checked and are never shown to the user. "
            "Then fill not_stated: compare the question with the quotes and write what it asks that "
            "they do not state.\n"
            "Step 2, answer: write a helpful reply to the user's latest question, in your own words. "
            "If not_stated is not empty, the answer must say the guide does not state that part:\n"
            "- Answer the question actually asked, first: a yes/no question starts with yes or no; a "
            "how-to question goes straight to the steps.\n"
            "- Explain, do not paste: rephrase the guide, combine facts from several excerpts, and leave "
            "out sentences that do not help with this question.\n"
            "- For a procedure, give clear steps (a short numbered list when there are several), keeping "
            "menu paths and button names exactly as the guide writes them (e.g. Settings > General > "
            "Auto-Lock).\n"
            "- Use the conversation to understand follow-ups (e.g. 'swipe from where?' asks about the "
            "feature just discussed). Do not repeat an earlier answer: give what is new.\n"
            "- Every fact must come from the excerpts. Never use outside knowledge, even if you are sure.\n"
            "- Do not infer or generalise. A similar feature is not the one asked about: if the user asks "
            "about one thing and the excerpts only describe a related but different one, the answer is "
            "not yes. Say the guide does not state it, then give the closest facts it does state "
            "(found=true). The same applies to any detail the excerpts do not give.\n"
            "- Some icons in the guide are images missing from the text (e.g. 'tap .'): call them 'the "
            "icon shown in the guide'; never guess what they look like.\n"
            "- If the excerpts contain nothing relevant, set found=false and leave the answer empty.\n"
            "- After each sentence or step, put the number of the excerpt that supports it in square "
            "brackets, e.g. 'Press the Home button. [2]'. Do not mention excerpts or sources in any "
            "other way.\n"
            "- Be concise: usually two to five sentences or steps.\n\n"
            "Excerpts:\n{context}",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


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


def format_context(docs: list[Document]) -> str:
    """Numbered excerpts with their section and pages, as referenced by the evidence numbers."""
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        pages = f"p. {m['page_start']}" + (f"-{m['page_end']}" if m["page_end"] != m["page_start"] else "")
        parts.append(f"[{i}] ({m['section_path']}, {pages})\n{d.page_content}")
    return "\n\n".join(parts)


def make_rag_answer_node(
    llm: BaseChatModel,
    retriever: DenseRetriever,
    reranker: FastEmbedReranker,
    min_score: float,
    history_messages: int,
) -> Callable[[GraphState], GraphState]:
    # A JSON-schema dict (not the Pydantic class) makes the output stream as growing partial dicts. Strict mode
    # keeps the schema's field order; without it the model wrote `found` before looking at the evidence.
    answerer = ANSWER_PROMPT | llm.with_structured_output(
        GroundedAnswer.model_json_schema(), method="json_schema", strict=True
    )
    replier = make_replier(llm)

    def not_found(state: GraphState, history: list, docs: list[Document]) -> GraphState:
        reply = stream_reply(replier, "not_found", history, state["standalone_question"])
        return {"documents": docs, "found": False, "answer": reply, "sources": [], "messages": [AIMessage(reply)]}

    def rag_answer(state: GraphState) -> GraphState:
        write = get_stream_writer()
        query = state["standalone_question"]
        history = recent_history(state["messages"][:-1], history_messages)

        reranked = list(reranker.compress_documents(retriever.invoke(query), query))
        write({"search": {"query": query, "documents": reranked}})  # the UI's search step
        # Only excerpts above the threshold are shown to the model.
        docs = [d for d in reranked if d.metadata["rerank_score"] >= min_score]
        if not docs:
            return not_found(state, history, reranked)

        partial: dict = {}
        notes: Footnotes | None = None
        checked, received, shown = False, "", ""
        for partial in answerer.stream({"context": format_context(docs), "history": history, "question": query}):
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
            return not_found(state, history, reranked)
        if tail := notes.finish():
            write({"answer_delta": tail})
            shown += tail
        answer = shown.strip()
        return {
            "documents": reranked,
            "found": True,
            "answer": answer,
            "sources": notes.sources,
            "messages": [AIMessage(f"{answer}\n\n{format_sources(notes.sources)}")],
        }

    return rag_answer
