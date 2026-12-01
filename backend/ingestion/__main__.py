"""Ingestion pipeline: python -m backend.ingestion [--recreate]  (parse → chunk → records → embed and sync)."""

from __future__ import annotations

import argparse
import logging
import warnings

from backend.ingestion.chunker import chunk_document
from backend.ingestion.indexer import ensure_collection, sync_records
from backend.ingestion.metadata import build_records
from backend.ingestion.parser import parse_pdf
from backend.settings import get_ingestion_settings
from backend.shared import get_embeddings, get_qdrant_client, quiet_http_logs

log = logging.getLogger("ingestion")


def run(recreate: bool = False) -> None:
    settings = get_ingestion_settings()

    root = parse_pdf(settings.pdf_path)
    sections = [s for s in root.walk() if s.level]
    log.info("parsed %s: %d sections, %d blocks", settings.pdf_path.name, len(sections),
             sum(len(s.blocks) for s in sections))

    records = build_records(chunk_document(root), source=settings.pdf_path.name)
    sizes = [r.token_count for r in records]
    log.info("chunked: %d chunks, max %d / median %d tokens", len(records), max(sizes), sorted(sizes)[len(sizes) // 2])

    embeddings = get_embeddings(settings, batch_size=settings.embed_batch_size)
    dim = len(embeddings.embed_documents(["dimension probe"])[0])
    client = get_qdrant_client(settings)
    ensure_collection(client, settings.qdrant_collection, dim, recreate)
    sync_records(client, settings.qdrant_collection, embeddings, records, settings.embed_batch_size)
    log.info("collection %s now holds %d points", settings.qdrant_collection,
             client.count(settings.qdrant_collection, exact=True).count)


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
