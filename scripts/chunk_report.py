"""Chunk statistics, or chunks + metadata of one section: python -m scripts.chunk_report <pdf> [--show TITLE]."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

from backend.ingestion.chunking.chunker import chunk_document
from backend.ingestion.config import get_ingestion_settings
from backend.ingestion.chunking.metadata import build_records
from backend.ingestion.parsing.parser import parse_pdf


def report(pdf: str, show: str | None) -> None:
    settings = get_ingestion_settings()
    records = build_records(chunk_document(parse_pdf(pdf)), source=Path(pdf).name)
    if show:
        for r in records:
            if show.lower() in r.section_path.lower():
                print(json.dumps(r.metadata(), indent=2, ensure_ascii=False))
                print(r.text, "\n")
        return
    sizes = [r.token_count for r in records]
    print(f"chunks: {len(records)}   max {max(sizes)}   median {sorted(sizes)[len(sizes) // 2]} tokens")
    print(f"limits: max {settings.max_chunk_tokens}, min {settings.min_chunk_tokens}, overlap {settings.overlap_tokens}")
    print("by split level:", dict(Counter(r.split_level for r in records)))
    print(f"over max: {sum(x > settings.max_chunk_tokens for x in sizes)}   "
          f"under min: {sum(x < settings.min_chunk_tokens for x in sizes)}")
    print(f"multi-page chunks: {sum(r.page_start != r.page_end for r in records)}")
    split = Counter(r.parent_id for r in records if r.total_parts > 1)
    print(f"sections split into parts: {len(split)} ({sum(split.values())} chunks)   "
          f"unique chunk ids: {len({r.chunk_id for r in records})}/{len(records)}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Chunk the guide and print statistics.")
    ap.add_argument("pdf")
    ap.add_argument("--show", help="print chunks and metadata whose section path contains this text")
    args = ap.parse_args()
    report(args.pdf, args.show)
