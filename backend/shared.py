"""What ingestion and the chatbot share: the local embedding model, the Qdrant client and quiet HTTP logs."""

from __future__ import annotations

import logging

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient

from backend.settings import AppSettings, IngestionSettings, use_hf_token

# Their per-request INFO lines include full endpoint URLs (e.g. the Qdrant cluster).
NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "huggingface_hub")


class LocalEmbeddings(BaseModel, Embeddings):
    """LangChain adapter around a FastEmbed model; queries get the model's instruction prefix."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: TextEmbedding
    query_prefix: str = ""
    batch_size: int = 64

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        query = f"{self.query_prefix} {text}" if self.query_prefix else text
        return self.embed_documents([query])[0]


def get_embeddings(settings: AppSettings | IngestionSettings, batch_size: int = 64) -> LocalEmbeddings:
    """Load the model once; downloaded into MODEL_CACHE_DIR on first use."""
    use_hf_token(settings)
    model = TextEmbedding(model_name=settings.embedding_model, cache_dir=str(settings.model_cache_dir))
    return LocalEmbeddings(model=model, query_prefix=settings.query_prefix, batch_size=batch_size)


def get_qdrant_client(settings: AppSettings | IngestionSettings, timeout: int = 60) -> QdrantClient:
    if not (settings.qdrant_url and settings.qdrant_api_key):
        raise SystemExit("QDRANT_URL and QDRANT_API_KEY must be set in .env (see .env.example)")
    return QdrantClient(
        url=str(settings.qdrant_url),
        api_key=settings.qdrant_api_key.get_secret_value(),
        timeout=timeout,
        # langchain-qdrant pins qdrant-client < 1.16, older than the cloud server; the calls used here
        # (search, upsert, scroll, count) are stable across these versions, so skip the version warning.
        check_compatibility=False,
    )


def quiet_http_logs() -> None:
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
