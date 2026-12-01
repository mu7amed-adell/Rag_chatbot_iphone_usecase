"""Chunk statistics, or the chunks produced from one section."""

from __future__ import annotations

import argparse
import sys
import warnings
from collections import Counter

from ingestion.chunker import chunk_document
from ingestion.config import get_ingestion_settings
from ingestion.parser import parse_pdf


def report(pdf: str, show: str | None) -> None:
    settings = get_ingestion_settings()
    chunks = chunk_document(parse_pdf(pdf))
    if show:
        for c in chunks:
            if show.lower() in " > ".join(c.origin_path).lower():
                print(f"--- [{c.split_level}] p{c.page_start}-{c.page_end} {c.token_count} tokens")
                print(c.text, "\n")
        return
    sizes = [c.token_count for c in chunks]
    print(f"chunks: {len(chunks)}   max {max(sizes)}   median {sorted(sizes)[len(sizes) // 2]} tokens")
    print(f"limits: max {settings.max_chunk_tokens}, min {settings.min_chunk_tokens}, overlap {settings.overlap_tokens}")
    print("by split level:", dict(Counter(c.split_level for c in chunks)))
    print(f"over max: {sum(x > settings.max_chunk_tokens for x in sizes)}   "
          f"under min: {sum(x < settings.min_chunk_tokens for x in sizes)}")
    print(f"multi-page chunks: {sum(c.page_start != c.page_end for c in chunks)}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Chunk the guide and print statistics.")
    ap.add_argument("pdf")
    ap.add_argument("--show", help="print the chunks produced from sections matching this title")
    args = ap.parse_args()
    report(args.pdf, args.show)
