"""Ingestion pipeline: python -m ingestion [--recreate]."""

from __future__ import annotations

import argparse
import logging
import warnings

from qdrant_client import QdrantClient

from app.config import get_settings
from app.embeddings import get_embeddings
from ingestion.chunker import chunk_document
from ingestion.config import get_ingestion_settings
from ingestion.embedder import ensure_collection, sync_records
from ingestion.metadata import build_records
from ingestion.parser import parse_pdf

log = logging.getLogger("ingestion")


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse, chunk, embed and upload the guide to Qdrant.")
    ap.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub"):  # per-request logs include endpoint URLs
        logging.getLogger(noisy).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore")

    settings, ing = get_settings(), get_ingestion_settings()

    root = parse_pdf(ing.pdf_path)
    sections = [s for s in root.walk() if s.level]
    log.info("parsed %s: %d sections, %d blocks", ing.pdf_path.name, len(sections), sum(len(s.blocks) for s in sections))

    records = build_records(chunk_document(root), source=ing.pdf_path.name)
    sizes = [r.token_count for r in records]
    log.info("chunked: %d chunks, max %d / median %d tokens", len(records), max(sizes), sorted(sizes)[len(sizes) // 2])

    embeddings = get_embeddings(settings, batch_size=ing.embed_batch_size)
    dim = len(embeddings.embed_query("dimension probe"))
    client = QdrantClient(
        url=str(settings.qdrant_url), api_key=settings.qdrant_api_key.get_secret_value(), timeout=60
    )
    ensure_collection(client, settings.qdrant_collection, dim, args.recreate)
    sync_records(client, settings.qdrant_collection, embeddings, records, ing.embed_batch_size)
    log.info("collection %s now holds %d points", settings.qdrant_collection,
             client.count(settings.qdrant_collection, exact=True).count)


if __name__ == "__main__":
    main()
