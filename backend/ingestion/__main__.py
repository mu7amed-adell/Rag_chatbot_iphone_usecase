"""Command line entry point: python -m backend.ingestion [--recreate]."""

from __future__ import annotations

import argparse
import logging
import warnings

from backend.ingestion.pipeline import run


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse, chunk, embed and upload the guide to Qdrant.")
    ap.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub"):  # per-request logs include endpoint URLs
        logging.getLogger(noisy).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore")
    run(recreate=args.recreate)


if __name__ == "__main__":
    main()
