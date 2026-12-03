"""Show one section through every ingestion data model: python -m dev.scripts.inspect_models "VoiceOver basics"."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

# Use the cached tokenizers without asking Hugging Face for updates (and without its
# unauthenticated-request warning). Must be set before huggingface_hub is imported, which reads
# it once at import time. Run once with HF_HUB_OFFLINE=0 if the tokenizers are not cached yet.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pymupdf

from backend.ingestion.chunker import chunk_document, count_tokens
from backend.ingestion.metadata import build_records
from backend.ingestion.models import Block, Chunk, Section
from backend.ingestion.parser import Heading, build_tree, extract_elements
from backend.settings import get_ingestion_settings

STAGES = ("elements", "section", "chunks", "records")


def _short(text: str, width: int) -> str:
    text = text.replace("\n", " / ")
    return text if not width or len(text) <= width else text[: width - 3] + "..."


def _rule(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * max(0, 70 - len(title))}")


def find_section(root: Section, query: str) -> Section:
    """Match a title or a breadcrumb suffix, e.g. "VoiceOver basics" or "VoiceOver > VoiceOver basics"."""
    q = query.lower().strip()
    matches = [s for s in root.walk() if s.level and (s.breadcrumb.lower() == q or s.breadcrumb.lower().endswith(" > " + q))]
    matches = [s for s in matches if s.breadcrumb.lower() == q] or matches  # a full path wins
    if len(matches) == 1:
        return matches[0]
    if not matches:
        sys.exit(f"No section matches {query!r}. List them with: python -m dev.scripts.inspect_tree <pdf>")
    sys.exit(f"{query!r} is ambiguous, pass more of the path:\n" + "\n".join(f"  {s.breadcrumb}" for s in matches))


def _owns(chunk: Chunk, s: Section) -> bool:
    n = len(s.path)
    return chunk.section_path[:n] == s.path or chunk.origin_path[:n] == s.path


def show_elements(elements: list[Heading | Block], s: Section, width: int) -> None:
    _rule("1. extract_elements(): the flat list")
    start = next(i for i, e in enumerate(elements)
                 if isinstance(e, Heading) and (e.level, e.title, e.page) == (s.level, s.title, s.page))
    end = next((i for i in range(start + 1, len(elements))
                if isinstance(elements[i], Heading) and elements[i].level <= s.level), len(elements))
    for e in elements[start:end]:
        if isinstance(e, Heading):
            print(f"Heading {e.level}  {e.title!r:<45} p.{e.page}")
        else:
            print(f"Block   {e.kind:<9} p.{e.page:<4} {len(e.parts):>2} parts  {_short(e.text, width)}")


def show_section(s: Section, budget_tok: str, width: int) -> None:
    _rule("2. build_tree(): the Section")
    print("Section(")
    print(f"    title={s.title!r},\n    level={s.level},\n    page={s.page},\n    path={s.path!r},")
    print("    blocks=[")
    for b in s.blocks:
        header = f", header={b.header!r}" if b.header else ""
        print(f"        Block(kind={b.kind!r}, page={b.page}{header}, parts=[   # {count_tokens(b.text, budget_tok)} tok")
        for p in b.parts:
            print(f"            {_short(p, width)!r},")
        print("        ]),")
    print("    ],")
    print(f"    children={[c.title for c in s.children]!r},")
    print(")")
    print(f"# .page_end   -> {s.page_end}\n# .breadcrumb -> {s.breadcrumb!r}")


def show_chunks(chunks: list[Chunk], s: Section, embed_tok: str, width: int, full: bool) -> None:
    _rule("3. chunk_document(): the Chunks")
    for i, c in enumerate(x for x in chunks if _owns(x, s)):
        pages = f"p. {c.page_start}" + (f"-{c.page_end}" if c.page_end != c.page_start else "")
        print(f"\nChunk {i + 1}  split_level={c.split_level!r}  {pages}  "
              f"tokens: {c.token_count} re-ranker / {count_tokens(c.text, embed_tok)} embedding")
        print(f"  section_path = {' > '.join(c.section_path)}")
        print(f"  origin_path  = {' > '.join(c.origin_path)}")
        if full:
            print("  text:\n    " + c.text.replace("\n", "\n    "))
        else:
            print(f"  body: {_short(c.text.split(chr(10) * 2, 1)[-1], width)}")  # breadcrumb is section_path


def show_records(chunks: list[Chunk], s: Section, source: str) -> None:
    _rule("4. build_records(): the ChunkRecords (Qdrant point id + payload)")
    for c, r in zip(chunks, build_records(chunks, source=source)):
        if _owns(c, s):
            print(f"\nchunk_id = {r.chunk_id}")
            print(json.dumps(r.metadata(), indent=2, ensure_ascii=False))


def main() -> None:
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_ingestion_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("section", help='a section title or the end of its path, e.g. "VoiceOver > VoiceOver basics"')
    ap.add_argument("--pdf", default=str(settings.pdf_path), help="defaults to PDF_PATH from .env")
    ap.add_argument("--stage", choices=STAGES, action="append", help="show only this stage (repeatable)")
    ap.add_argument("--width", type=int, default=100, help="truncate text to this many characters (0 = no limit)")
    ap.add_argument("--full", action="store_true", help="print each chunk's full text")
    args = ap.parse_args()
    stages = args.stage or STAGES

    with pymupdf.open(args.pdf) as doc:
        elements = extract_elements(doc)
    root = build_tree(elements, title=Path(args.pdf).stem)
    s = find_section(root, args.section)

    if "elements" in stages:
        show_elements(elements, s, args.width)
    if "section" in stages:
        show_section(s, settings.rerank_model, args.width)
    if "chunks" in stages or "records" in stages:
        chunks = chunk_document(root)
        if "chunks" in stages:
            show_chunks(chunks, s, settings.embedding_model, args.width, args.full)
        if "records" in stages:
            show_records(chunks, s, source=Path(args.pdf).name)


if __name__ == "__main__":
    main()
