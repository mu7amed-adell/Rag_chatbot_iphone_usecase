"""Document tree: Sections (H1-H3) containing page-stamped Blocks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Literal

BlockKind = Literal["paragraph", "task", "note", "list", "table"]
# Where the content was cut, from coarsest to finest.
SplitLevel = Literal["section", "subheading", "block", "item", "sentence", "window"]


@dataclass
class Block:
    kind: BlockKind
    page: int
    parts: list[str]
    # Kept apart from the rows so it can be repeated if a table is split.
    header: str | None = None

    @property
    def text(self) -> str:
        parts = [f"- {p}" for p in self.parts] if self.kind == "list" else self.parts
        lines = ([self.header] if self.header else []) + parts
        return "\n".join(lines)


@dataclass
class Section:
    title: str
    level: int
    page: int
    path: tuple[str, ...] = ()
    blocks: list[Block] = field(default_factory=list)
    children: list["Section"] = field(default_factory=list)

    @property
    def page_end(self) -> int:
        """Last page covered by this section, including its subsections."""
        pages = [self.page] + [b.page for b in self.blocks]
        pages += [c.page_end for c in self.children]
        return max(pages)

    @property
    def breadcrumb(self) -> str:
        return " > ".join(self.path)

    def walk(self) -> Iterator["Section"]:
        """Depth-first iteration over this section and all descendants."""
        yield self
        for child in self.children:
            yield from child.walk()


@dataclass
class Chunk:
    """One retrieval unit: breadcrumb + body, as embedded and shown to the LLM."""

    text: str
    section_path: tuple[str, ...]
    page_start: int
    page_end: int
    split_level: SplitLevel
    token_count: int
    # Section that was split to produce this chunk; pieces of one split share it.
    origin_path: tuple[str, ...]
