"""Ask the RAG graph from the terminal: python -m scripts.ask "q1" ["q2" ...] [--conversation]."""

from __future__ import annotations

import argparse
import sys
import time
import warnings

from backend.graph.builder import ask, get_graph
from backend.graph.components.memory import new_thread_id


def main() -> None:
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("questions", nargs="+")
    ap.add_argument("--conversation", action="store_true", help="ask the questions as one chat (follow-ups)")
    args = ap.parse_args()

    graph = get_graph()
    chat = new_thread_id()
    for q in args.questions:
        start = time.perf_counter()
        state = ask(q, thread_id=chat if args.conversation else None, graph=graph)
        secs = time.perf_counter() - start
        scores = ", ".join(f"{d.metadata['rerank_score']:.2f}" for d in state.get("documents", []))
        outcome = "answered" if state["found"] else "no answer"
        print(f"\nQ: {q}\n   [{state['query_type']}: {outcome} in {secs:.1f}s; rerank scores: {scores or '-'}]")
        if state["standalone_question"] != q:
            print(f"   rewritten as: {state['standalone_question']}")
        print(state["messages"][-1].content)


if __name__ == "__main__":
    main()
