"""Command line entry point: python -m backend.ingestion [--recreate]."""

from __future__ import annotations

import argparse
import logging
import warnings

from backend.core.logs import quiet_http_logs
from backend.ingestion.pipeline import run


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse, chunk, embed and upload the guide to Qdrant.")
    ap.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    quiet_http_logs()
    warnings.filterwarnings("ignore")
    run(recreate=args.recreate)


if __name__ == "__main__":
    main()
