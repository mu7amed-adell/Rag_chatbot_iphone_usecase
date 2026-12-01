"""Citations from verified evidence: pages and sections come from chunk metadata, never from the LLM."""

from __future__ import annotations

import re

from langchain_core.documents import Document

from backend.graph.components.state import Evidence, Source

_TYPOGRAPHY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-", "–": "-"})


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_TYPOGRAPHY)).strip().strip(".").lower()


def verified_sources(docs: list[Document], evidence: list[Evidence]) -> list[int]:
    """Excerpt numbers whose quote really appears in that excerpt; unverifiable quotes are dropped."""
    ok = []
    for e in evidence:
        quote = _normalise(e.quote)
        if 1 <= e.source <= len(docs) and len(quote) >= 10 and quote in _normalise(docs[e.source - 1].page_content):
            ok.append(e.source)
    return ok


def sources_from(docs: list[Document], cited: list[int]) -> list[Source]:
    """Unique (section, pages) of the cited excerpts, in page order."""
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
