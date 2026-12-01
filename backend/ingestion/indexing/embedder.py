"""Embed chunk records and sync them into the Qdrant collection."""

from __future__ import annotations

import logging

from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from backend.ingestion.chunking.metadata import ChunkRecord

log = logging.getLogger(__name__)

# Payload fields worth filtering on; LangChain nests metadata under "metadata".
INDEXED_FIELDS = {
    "metadata.source": models.PayloadSchemaType.KEYWORD,
    "metadata.section_path": models.PayloadSchemaType.KEYWORD,
    "metadata.page_start": models.PayloadSchemaType.INTEGER,
}


def ensure_collection(client: QdrantClient, name: str, dim: int, recreate: bool) -> None:
    """Create the collection (cosine, `dim`) if needed; refuse a dimension mismatch."""
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
        log.info("deleted collection %s", name)
    if not client.collection_exists(name):
        client.create_collection(name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        for field, schema in INDEXED_FIELDS.items():
            client.create_payload_index(name, field_name=field, field_schema=schema)
        log.info("created collection %s (dim=%d, cosine)", name, dim)
        return
    existing = client.get_collection(name).config.params.vectors.size
    if existing != dim:
        raise ValueError(f"collection {name} has dim {existing}, model gives {dim}; rerun with --recreate")


def sync_records(
    client: QdrantClient, name: str, embeddings: Embeddings, records: list[ChunkRecord], batch_size: int
) -> None:
    """Upsert all records, then delete points of the same source that no longer exist."""
    store = QdrantVectorStore(client=client, collection_name=name, embedding=embeddings)
    store.add_texts(
        texts=[r.text for r in records],
        metadatas=[r.metadata() for r in records],
        ids=[r.chunk_id for r in records],
        batch_size=batch_size,
    )
    log.info("upserted %d chunks", len(records))

    source = records[0].source
    current = {r.chunk_id for r in records}
    flt = models.Filter(must=[models.FieldCondition(key="metadata.source", match=models.MatchValue(value=source))])
    stale, offset = [], None
    while True:
        points, offset = client.scroll(name, scroll_filter=flt, limit=256, offset=offset, with_payload=False)
        stale += [p.id for p in points if str(p.id) not in current]
        if offset is None:
            break
    if stale:
        client.delete(name, points_selector=models.PointIdsList(points=stale))
    log.info("removed %d stale chunks", len(stale))
