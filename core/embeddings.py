"""Embedding model client, shared by ingestion and retrieval so both use the same vector space."""

from __future__ import annotations

from langchain_openai import OpenAIEmbeddings

from core.settings import ServiceSettings


def get_embeddings(settings: ServiceSettings, batch_size: int = 64) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=str(settings.openrouter_base_url),
        api_key=settings.openrouter_api_key.get_secret_value(),
        # Send raw text: the default pre-tokenizes with tiktoken, which only OpenAI models accept.
        check_embedding_ctx_length=False,
        chunk_size=batch_size,
    )
