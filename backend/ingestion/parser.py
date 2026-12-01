"""Parse the PDF into a Section/Block tree using font styles (the PDF has no bookmarks)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pymupdf

from backend.ingestion.models import Block, BlockKind, Section

# From the font census (python -m dev.scripts.inspect_tree --census).
HEADING_STYLES: dict[tuple[float, str], int] = {
    (20.0, "MyriadSet-Semibold"): 1,
    (14.0, "MyriadSet-Medium"): 2,
    (12.0, "MyriadSet-Semibold"): 3,
}
BODY_SIZE = 10.0
TABLE_SIZE = 8.5

FOOTER_TOP = 0.9  # running footer below this page-height fraction
# Chapter-opener badge ("Appendix" label), top-right, outside the text column.
BADGE_MAX_Y = 0.15
BADGE_MIN_X = 0.75

EXCLUDED_SECTIONS = {"Contents"}

NOTE_PREFIXES = ("Note:", "Important:", "WARNING:", "Tip:")
BULLET = "•"

# The guide uses non-breaking and narrow spaces ("iPhone\xa05s").
_WHITESPACE = re.compile(r"[\s\u00a0\u202f\u2009]+")


def normalize(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def _is_bold(font: str) -> bool:
    return "Semibold" in font or "Bold" in font


@dataclass
class Heading:
    level: int
    title: str
    page: int


@dataclass
class _Line:
    raw: str  # original spacing, needed to join wrapped lines
    spans: list[dict]
    size: float
    font: str
    x: float
    page: int
    block_no: int


def _iter_lines(page: pymupdf.Page) -> Iterator[_Line]:
    footer_y = page.rect.height * FOOTER_TOP
    badge_y, badge_x = page.rect.height * BADGE_MAX_Y, page.rect.width * BADGE_MIN_X
    for block_no, block in enumerate(page.get_text("dict")["blocks"]):
        if block["type"] != 0:  # image
            continue
        for line in block["lines"]:
            x0, y0 = line["bbox"][0], line["bbox"][1]
            if y0 >= footer_y or (y0 < badge_y and x0 > badge_x):
                continue
            # Bullets are drawn twice (text glyph + Symbol-font glyph): keep one.
            spans = [s for s in line["spans"] if s["font"] != "Symbol"]
            styled = [s for s in spans if s["text"].strip()]
            if not styled:
                continue
            # The bullet glyph is 7pt; style the line by its first real text span.
            first = next((s for s in styled if s["text"].strip() != BULLET), styled[0])
            yield _Line(
                raw="".join(s["text"] for s in spans),
                spans=styled,
                size=round(first["size"], 1),
                font=first["font"],
                x=styled[0]["bbox"][0],  # includes the bullet, for indent checks
                page=page.number + 1,  # 1-based = printed page number
                block_no=block_no,
            )


def _join(prev: str, nxt: str) -> str:
    """Join wrapped lines; no space after a line-final hyphen or slash."""
    if prev and not prev[-1].isspace() and prev.rstrip()[-1:] in "-/":
        return prev + nxt
    return prev.rstrip() + " " + nxt.lstrip()


class _BlockBuilder:
    """Accumulates lines into one Block."""

    def __init__(self) -> None:
        self.kind: BlockKind | None = None
        self.page = 0
        self.block_no = -1
        self.parts: list[str] = []
        self.header: str | None = None
        self.indent_x = 0.0  # bullet / row-label x, to detect continuation lines
        self.row_has_desc = False

    def flush(self) -> Block | None:
        block = None
        parts = [normalize(p) for p in self.parts if normalize(p)]
        if self.kind and (parts or self.header):
            block = Block(kind=self.kind, page=self.page, parts=parts, header=self.header)
        self.__init__()
        return block

    def start(self, kind: BlockKind, line: _Line) -> None:
        self.kind, self.page, self.block_no = kind, line.page, line.block_no


def extract_elements(doc: pymupdf.Document) -> list[Heading | Block]:
    elements: list[Heading | Block] = []
    cur = _BlockBuilder()

    def emit(block: Block | None) -> None:
        if block:
            elements.append(block)

    for page in doc:
        emit(cur.flush())  # blocks never cross a page boundary
        for line in _iter_lines(page):
            text = normalize(line.raw)
            level = HEADING_STYLES.get((line.size, line.font))

            if level:
                emit(cur.flush())
                prev = elements[-1] if elements else None
                if isinstance(prev, Heading) and prev.level == level and prev.page == line.page:
                    prev.title = f"{prev.title} {text}"  # heading wrapped onto two lines
                else:
                    elements.append(Heading(level, text, line.page))
                continue

            # Tables: one PyMuPDF block per row; label and description are separate lines.
            if line.size == TABLE_SIZE:
                is_header = "Bold" in line.font and "Semibold" not in line.font
                if is_header:
                    if cur.kind == "table" and cur.block_no == line.block_no and not cur.parts:
                        cur.header = f"{cur.header} | {text}"  # next header column
                    else:
                        emit(cur.flush())
                        cur.start("table", line)
                        cur.header = text
                    continue
                if cur.kind != "table":
                    emit(cur.flush())
                    cur.start("table", line)
                if line.block_no != cur.block_no or not cur.parts:  # new row
                    cur.block_no = line.block_no
                    cur.indent_x = line.x
                    cur.row_has_desc = False
                    cur.parts.append(line.raw)
                elif not cur.row_has_desc and line.x > cur.indent_x + 20:  # description column
                    cur.parts[-1] = cur.parts[-1].rstrip() + ": " + line.raw.lstrip()
                    cur.row_has_desc = True
                else:  # wrapped line within the same column
                    cur.parts[-1] = _join(cur.parts[-1], line.raw)
                continue

            # Other sizes are decoration: cover, 55pt chapter numbers, figure labels.
            if line.size != BODY_SIZE:
                continue

            if text.startswith(BULLET):
                if cur.kind != "list":
                    emit(cur.flush())
                    cur.start("list", line)
                    cur.indent_x = line.x
                cur.block_no = line.block_no
                cur.parts.append(text.lstrip(BULLET).strip())
                continue
            if cur.kind == "list" and line.block_no == cur.block_no and line.x > cur.indent_x + 2:
                cur.parts[-1] = _join(cur.parts[-1], line.raw)
                continue

            if cur.kind in ("paragraph", "task", "note") and line.block_no == cur.block_no:
                cur.parts[-1] = _join(cur.parts[-1], line.raw)
                continue
            emit(cur.flush())
            cur.start(_paragraph_kind(line, text), line)
            cur.parts.append(line.raw)

    emit(cur.flush())
    return elements


def _paragraph_kind(line: _Line, text: str) -> BlockKind:
    """Note: starts with a label. Task: bold lead-in sentence, e.g. "Turn iPhone off." """
    if text.startswith(NOTE_PREFIXES):
        return "note"
    lead = line.spans[0]
    if _is_bold(lead["font"]) and len(line.spans) > 1 and lead["text"].strip().endswith("."):
        return "task"
    return "paragraph"


def build_tree(elements: list[Heading | Block], title: str) -> Section:
    root = Section(title=title, level=0, page=1)
    stack = [root]
    for el in elements:
        if isinstance(el, Heading):
            while stack[-1].level >= el.level:
                stack.pop()
            parent = stack[-1]
            section = Section(el.title, el.level, el.page, path=parent.path + (el.title,))
            parent.children.append(section)
            stack.append(section)
        else:
            stack[-1].blocks.append(el)

    # Text before the first chapter is the cover page.
    root.blocks = []
    root.children = [c for c in root.children if c.title not in EXCLUDED_SECTIONS]
    return root


def parse_pdf(path: str | Path) -> Section:
    path = Path(path)
    with pymupdf.open(path) as doc:
        elements = extract_elements(doc)
    return build_tree(elements, title=path.stem)
