"""Print the dense retrieval results for a question: python -m scripts.search "question"."""

from __future__ import annotations

import argparse
import sys
import warnings

from app.config import get_settings
from app.retriever import get_retriever


def main() -> None:
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--k", type=int, help="override RETRIEVAL_K")
    args = ap.parse_args()

    retriever = get_retriever(get_settings())
    if args.k:
        retriever.k = args.k
    for rank, doc in enumerate(retriever.invoke(args.question), 1):
        m = doc.metadata
        pages = f"p{m['page_start']}" + (f"-{m['page_end']}" if m["page_end"] != m["page_start"] else "")
        print(f"{rank:>2}. {m['dense_score']:.3f}  {pages:<8} {m['section_path']}  [{m['split_level']} {m['part']}/{m['total_parts']}]")


if __name__ == "__main__":
    main()
