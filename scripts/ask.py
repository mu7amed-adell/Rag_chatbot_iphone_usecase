"""Ask the RAG graph questions from the terminal: python -m scripts.ask "question" ["question" ...]."""

from __future__ import annotations

import argparse
import sys
import time
import warnings

from backend.graph.builder import ask, get_graph


def main() -> None:
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("questions", nargs="+")
    args = ap.parse_args()

    graph = get_graph()
    for q in args.questions:
        start = time.perf_counter()
        state = ask(q, graph)
        secs = time.perf_counter() - start
        scores = ", ".join(f"{d.metadata['rerank_score']:.2f}" for d in state.get("documents", []))
        print(f"\nQ: {q}\n   [{'answered' if state['found'] else 'refused'} in {secs:.1f}s; rerank scores: {scores}]")
        print(state["messages"][-1].content)


if __name__ == "__main__":
    main()
