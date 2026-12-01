"""Inspect the parsed tree: python -m scripts.inspect_tree <pdf> [--census | --validate | --section TITLE]."""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter

import pymupdf

from backend.ingestion.models import Section
from backend.ingestion.parsing.parser import BODY_SIZE, FOOTER_TOP, HEADING_STYLES, normalize, parse_pdf


def font_census(doc: pymupdf.Document, top: int = 20) -> None:
    sizes: Counter = Counter()
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for s in line["spans"]:
                    if s["text"].strip():
                        sizes[(round(s["size"], 1), s["font"])] += len(s["text"])
    print(f"{'size':>6}  {'font':<28} chars")
    for (size, font), n in sizes.most_common(top):
        print(f"{size:>6}  {font:<28} {n}")


def print_outline(root: Section) -> None:
    for s in root.walk():
        if s.level == 0:
            continue
        kinds = Counter(b.kind for b in s.blocks)
        chars = sum(len(b.text) for b in s.blocks)
        kind_str = " ".join(f"{k}:{v}" for k, v in sorted(kinds.items()))
        pages = f"p{s.page}" if s.page == s.page_end else f"p{s.page}-{s.page_end}"
        print(f"{'  ' * (s.level - 1)}{s.title}  [{pages}] {chars} chars  {kind_str}")


def print_section(root: Section, title: str) -> None:
    matches = [s for s in root.walk() if s.title.lower() == title.lower()]
    if not matches:
        sys.exit(f"No section titled {title!r}")
    for s in matches:
        print(f"=== {s.breadcrumb}  (H{s.level}, pages {s.page}-{s.page_end})")
        for b in s.blocks:
            print(f"\n[{b.kind} p{b.page}]")
            print(b.text)
        for c in s.children:
            print(f"\n  -> subsection: {c.title} (p{c.page})")


def printed_contents(doc: pymupdf.Document) -> tuple[set, set]:
    """Read (title, page) pairs for chapters and sections from the printed Contents."""
    chapters, sections = set(), set()
    in_contents = False
    for page in doc:
        footer_y = page.rect.height * FOOTER_TOP
        numbers: dict[int, int] = {}  # baseline -> page number
        titles: list[tuple[int, str, bool]] = []  # (baseline, title, is_chapter)
        entries: list[tuple[str, int, bool]] = []  # (title, page, is_chapter)
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans or line["bbox"][1] >= footer_y:
                    continue
                raw = "".join(x["text"] for x in spans)
                s, text = spans[0], normalize(raw)
                key = (round(s["size"], 1), s["font"])
                if HEADING_STYLES.get(key) == 1:
                    in_contents = text == "Contents"
                    continue
                is_chapter = any(round(x["size"], 1) == 12.0 for x in spans)
                inline = re.match(r"^(\d+)\s+(.+)$", text)
                if inline and "\t" in raw:  # later pages: "141\t Title" on one line
                    entries.append((inline.group(2), int(inline.group(1)), is_chapter))
                    continue
                y = round(line["bbox"][1] / 4)  # early pages: number and title share a baseline
                if key[0] == BODY_SIZE and text.isdigit():
                    numbers[y] = int(text)
                elif is_chapter or key[0] == BODY_SIZE:
                    titles.append((y, text, is_chapter))
        if not in_contents:
            continue
        for y, text, is_chapter in titles:
            page_no = numbers.get(y) or numbers.get(y - 1) or numbers.get(y + 1)
            if page_no is not None:
                entries.append((text, page_no, is_chapter))
        for text, page_no, is_chapter in entries:
            if is_chapter:
                chapters.add((re.sub(r"^(Chapter \d+|Appendix [A-Z]):\s*", "", text), page_no))
            else:
                sections.add((text, page_no))
    return chapters, sections


def validate(doc: pymupdf.Document, root: Section) -> None:
    toc_ch, toc_sec = printed_contents(doc)
    found_ch = {(s.title, s.page) for s in root.walk() if s.level == 1}
    found_sec = {(s.title, s.page) for s in root.walk() if s.level == 2}
    for label, toc, found in (("Chapters (H1)", toc_ch, found_ch), ("Sections (H2)", toc_sec, found_sec)):
        hit = toc & found
        print(f"{label}: printed={len(toc)} detected={len(found)} matched={len(hit)}")
        for t in sorted(toc - found, key=lambda x: x[1]):
            print(f"   missing (in Contents, not detected): {t}")
        for t in sorted(found - toc, key=lambda x: x[1]):
            print(f"   extra   (detected, not in Contents): {t}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("--census", action="store_true", help="print font style usage")
    ap.add_argument("--section", help="print all blocks of the section with this title")
    ap.add_argument("--validate", action="store_true", help="compare headings with printed Contents")
    args = ap.parse_args()

    if args.census:
        with pymupdf.open(args.pdf) as doc:
            font_census(doc)
        return
    root = parse_pdf(args.pdf)
    if args.section:
        print_section(root, args.section)
    elif args.validate:
        with pymupdf.open(args.pdf) as doc:
            validate(doc, root)
    else:
        print_outline(root)


if __name__ == "__main__":
    main()
