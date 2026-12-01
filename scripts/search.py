"""Print retrieval results for a question: python -m scripts.search "question" [--rerank]."""

from __future__ import annotations

import argparse
import sys
import time
import warnings

from langchain_core.documents import Document

from backend.retrieval.config import get_retrieval_settings
from backend.retrieval.reranker import get_reranker
from backend.retrieval.retriever import get_retriever


def _line(rank: int, doc: Document, score_key: str) -> str:
    m = doc.metadata
    pages = f"p{m['page_start']}" + (f"-{m['page_end']}" if m["page_end"] != m["page_start"] else "")
    return f"{rank:>2}. {m[score_key]:.3f}  {pages:<8} {m['section_path']}  [{m['split_level']} {m['part']}/{m['total_parts']}]"


def main() -> None:
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--k", type=int, help="override RETRIEVAL_K")
    ap.add_argument("--rerank", action="store_true", help="re-rank the candidates and show the top N")
    args = ap.parse_args()

    settings = get_retrieval_settings()
    retriever = get_retriever(settings)
    if args.k:
        retriever.k = args.k
    docs = retriever.invoke(args.question)
    if not args.rerank:
        for rank, doc in enumerate(docs, 1):
            print(_line(rank, doc, "dense_score"))
        return

    for rank, doc in enumerate(docs, 1):
        doc.metadata["dense_rank"] = rank
    reranker = get_reranker(settings)
    start = time.perf_counter()
    top = reranker.compress_documents(docs, args.question)
    ms = (time.perf_counter() - start) * 1000
    print(f"re-ranked {len(docs)} candidates in {ms:.0f} ms; top {len(top)} (dense rank -> rerank score):")
    for rank, doc in enumerate(top, 1):
        print(f"{_line(rank, doc, 'rerank_score')}  (was #{doc.metadata['dense_rank']})")


if __name__ == "__main__":
    main()
