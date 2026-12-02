"""Citations from verified evidence: footnote numbers, pages and sections come from code, never from the LLM."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from langchain_core.documents import Document

from backend.graph.state import Source

if TYPE_CHECKING:
    from backend.graph.nodes.rag_answer import Evidence

_TYPOGRAPHY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-", "–": "-"})
_MARKER = re.compile(r"(\s*)\[(\d+(?:\s*,\s*\d+)*)\]")  # the model's excerpt markers, e.g. [3] or [1, 4]
_UNFINISHED = re.compile(r"\s*\[[\d,\s]*$")  # a marker cut off at the end of a streamed piece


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


def page_label(s: Source) -> str:
    return f"p. {s['page_start']}" if s["page_start"] == s["page_end"] else f"pp. {s['page_start']}–{s['page_end']}"


def source_label(s: Source) -> str:
    return f"{s['section_path'].replace(' > ', ' › ')} · {page_label(s)}"


class Footnotes:
    """Rewrites excerpt markers into footnote numbers [1], [2]... as the answer streams; unverified ones are dropped."""

    def __init__(self, docs: list[Document], verified: list[int]) -> None:
        self.docs, self.verified = docs, set(verified)
        self.sources: list[Source] = []
        self._numbers: dict[tuple, int] = {}  # one number per (section, pages), even across excerpts
        self._pending = ""

    def _key(self, excerpt: int) -> tuple:
        m = self.docs[excerpt - 1].metadata
        return m["section_path"], m["page_start"], m["page_end"]

    def _number(self, excerpt: int) -> int:
        key = self._key(excerpt)
        if key not in self._numbers:
            self._numbers[key] = len(self._numbers) + 1
            self.sources.append(Source(number=self._numbers[key], section_path=key[0], page_start=key[1], page_end=key[2]))
        return self._numbers[key]

    def _replace(self, match: re.Match) -> str:
        excerpts = [int(x) for x in match.group(2).split(",")]
        numbers = sorted({self._number(n) for n in excerpts if n in self.verified})
        return match.group(1) + "".join(f"[{n}]" for n in numbers) if numbers else ""

    def feed(self, delta: str) -> str:
        """Next piece of the answer, with markers renumbered; an unfinished marker waits for the next piece."""
        text = self._pending + delta
        cut = m.start() if (m := _UNFINISHED.search(text)) else len(text)
        self._pending = text[cut:]
        return _MARKER.sub(self._replace, text[:cut])

    def finish(self) -> str:
        """Flush the last piece and cite verified sources the model never marked, so none is lost."""
        tail, self._pending = _MARKER.sub(self._replace, self._pending), ""
        extra = "".join(f"[{self._number(n)}]" for n in sorted(self.verified) if self._key(n) not in self._numbers)
        return tail + (f" {extra}" if extra else "")


def format_sources(sources: list[Source]) -> str:
    """Plain-text footnote list, kept in the stored message for the terminal and the history."""
    return "Sources:\n" + "\n".join(f"[{s['number']}] {source_label(s)}" for s in sources)
