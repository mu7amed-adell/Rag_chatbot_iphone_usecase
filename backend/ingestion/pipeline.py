"""Ingestion pipeline: parse → chunk → records → embed and sync to Qdrant."""

from __future__ import annotations

import logging

from backend.core.embeddings import get_embeddings
from backend.core.settings import get_vector_store_settings
from backend.core.vectorstore import get_qdrant_client
from backend.ingestion.chunking.chunker import chunk_document
from backend.ingestion.chunking.metadata import build_records
from backend.ingestion.config import get_ingestion_settings
from backend.ingestion.indexing.embedder import ensure_collection, sync_records
from backend.ingestion.parsing.parser import parse_pdf

log = logging.getLogger("ingestion")


def run(recreate: bool = False) -> None:
    settings, ing = get_vector_store_settings(), get_ingestion_settings()

    root = parse_pdf(ing.pdf_path)
    sections = [s for s in root.walk() if s.level]
    log.info("parsed %s: %d sections, %d blocks", ing.pdf_path.name, len(sections), sum(len(s.blocks) for s in sections))

    records = build_records(chunk_document(root), source=ing.pdf_path.name)
    sizes = [r.token_count for r in records]
    log.info("chunked: %d chunks, max %d / median %d tokens", len(records), max(sizes), sorted(sizes)[len(sizes) // 2])

    embeddings = get_embeddings(settings, batch_size=ing.embed_batch_size)
    dim = len(embeddings.embed_documents(["dimension probe"])[0])
    client = get_qdrant_client(settings)
    ensure_collection(client, settings.qdrant_collection, dim, recreate)
    sync_records(client, settings.qdrant_collection, embeddings, records, ing.embed_batch_size)
    log.info("collection %s now holds %d points", settings.qdrant_collection,
             client.count(settings.qdrant_collection, exact=True).count)
