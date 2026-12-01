"""Qdrant client, shared by ingestion (writes) and retrieval (reads)."""

from __future__ import annotations

from qdrant_client import QdrantClient

from backend.core.settings import VectorStoreSettings


def get_qdrant_client(settings: VectorStoreSettings, timeout: int = 60) -> QdrantClient:
    return QdrantClient(
        url=str(settings.qdrant_url),
        api_key=settings.qdrant_api_key.get_secret_value(),
        timeout=timeout,
        # langchain-qdrant pins qdrant-client < 1.16, older than the cloud server; the calls used here
        # (search, upsert, scroll, count) are stable across these versions, so skip the version warning.
        check_compatibility=False,
    )
