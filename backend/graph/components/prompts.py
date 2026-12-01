"""Prompts, the excerpt block shown to the model, and fixed replies."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

NOT_FOUND_REPLY = (
    "I couldn't find this in the iPhone User Guide, so I can't answer it. "
    "Try rephrasing, or ask about a feature the guide covers."
)

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's latest question so it can be understood without the conversation, "
            "resolving pronouns and references (e.g. 'it', 'that setting') from the history. "
            "Do not answer it. Return only the rewritten question.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about the iPhone User Guide (iOS 7.1) using ONLY the numbered "
            "excerpts below. Rules:\n"
            "- First fill evidence: copy, word for word, the sentences from the excerpts that support "
            "your answer, each with its excerpt number. Then write the answer using only what those "
            "quotes say.\n"
            "- Use only facts stated in the excerpts. Never use outside knowledge, even if you are sure.\n"
            "- Do not infer or generalise. If the excerpts describe something closely related but not "
            "exactly what was asked, set found=true, start the answer by saying the guide does not "
            "state that, then give the closest facts it does state.\n"
            "- If the excerpts contain nothing relevant, set found=false and leave the answer empty.\n"
            "- If they answer only part of the question, answer that part and say what is not covered.\n"
            "- Keep the guide's exact steps and menu paths (e.g. Settings > General > Auto-Lock).\n"
            "- After each sentence, put the number of the excerpt that supports it in square brackets, "
            "e.g. 'Press the Home button. [2]'. Do not mention excerpts or sources in any other way.\n"
            "- Be concise and do not repeat yourself.\n\n"
            "Excerpts:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def format_context(docs: list[Document]) -> str:
    """Numbered excerpts with their section and pages, as referenced by the evidence numbers."""
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        pages = f"p. {m['page_start']}" + (f"-{m['page_end']}" if m["page_end"] != m["page_start"] else "")
        parts.append(f"[{i}] ({m['section_path']}, {pages})\n{d.page_content}")
    return "\n\n".join(parts)
