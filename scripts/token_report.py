"""Tokenizer evidence (shared vocabulary, tiktoken gap, section sizes): python -m scripts.token_report <pdf>."""

from __future__ import annotations

import argparse
import statistics
import sys
import warnings
from collections import defaultdict

import tiktoken

from ingestion.config import get_ingestion_settings
from ingestion.parser import parse_pdf
from ingestion.tokenizer import count_tokens, get_tokenizer


def report(pdf: str) -> None:
    root = parse_pdf(pdf)
    sections = [s for s in root.walk() if s.level]
    blocks = [(s, b) for s in sections for b in s.blocks]
    texts = [b.text for _, b in blocks]

    bge = get_tokenizer()
    rerank = get_tokenizer(get_ingestion_settings().rerank_model)
    oai = tiktoken.get_encoding("cl100k_base")

    same = sum(bge.encode(t).ids == rerank.encode(t).ids for t in texts)
    print("1. bge-m3 vs bge-reranker-base tokenizer")
    print(f"   identical token ids on {same}/{len(texts)} blocks\n")

    by_kind: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for (_, b), t in zip(blocks, texts):
        by_kind[b.kind].append((count_tokens(t), len(oai.encode(t))))
    print("2. bge-m3 vs tiktoken (cl100k_base) on the same text")
    print(f"   {'kind':<10}{'blocks':>7}{'bge-m3':>9}{'tiktoken':>10}{'ratio':>8}")
    total_b = total_o = 0
    for kind, pairs in sorted(by_kind.items(), key=lambda kv: -len(kv[1])):
        b_sum, o_sum = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
        total_b, total_o = total_b + b_sum, total_o + o_sum
        print(f"   {kind:<10}{len(pairs):>7}{b_sum:>9}{o_sum:>10}{b_sum / o_sum:>8.2f}")
    print(f"   {'TOTAL':<10}{len(texts):>7}{total_b:>9}{total_o:>10}{total_b / total_o:>8.2f}")
    specials = 2 * len(texts)  # <s> and </s> per block; tiktoken adds none
    print(f"   without bge-m3 special tokens: ratio {(total_b - specials) / total_o:.2f}\n")

    def section_text(s) -> str:
        return f"{s.breadcrumb}\n\n" + "\n\n".join(b.text for b in s.blocks)

    def section_tokens(s) -> int:
        return count_tokens(section_text(s)) if s.blocks else 0

    limit = 400
    misjudged = [
        (s, count_tokens(section_text(s)), len(oai.encode(section_text(s))))
        for s in sections
        if s.blocks and len(oai.encode(section_text(s))) <= limit < count_tokens(section_text(s))
    ]
    print(f"   sections tiktoken says fit in {limit} but bge-m3 says do not: {len(misjudged)}")
    for s, b_n, o_n in misjudged[:3]:
        print(f"     {s.breadcrumb}: tiktoken {o_n} -> bge-m3 {b_n}")
    print()

    sizes = [section_tokens(s) for s in sections if s.blocks]
    block_sizes = [count_tokens(t) for t in texts]
    buckets = [(0, 50), (51, 400), (401, 512), (513, 8192), (8193, 10**9)]
    print("3. Section sizes (breadcrumb + own blocks), bge-m3 tokens")
    print(f"   sections with text: {len(sizes)}   median {statistics.median(sizes):.0f}   max {max(sizes)}")
    for lo, hi in buckets:
        n = sum(lo <= x <= hi for x in sizes)
        label = f"{lo}-{hi}" if hi < 10**9 else f">{lo - 1}"
        print(f"   {label:>11}: {n:>4} sections")
    print(f"   largest single block: {max(block_sizes)} tokens")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")  # Hugging Face cache notices on Windows
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Token statistics for the parsed guide.")
    ap.add_argument("pdf")
    report(ap.parse_args().pdf)
