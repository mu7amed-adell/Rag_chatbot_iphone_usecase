"""Retrieval settings: candidate count, re-rank cut-off and relevance threshold."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, model_validator

from backend.core.settings import VectorStoreSettings, load_settings


class RetrievalSettings(VectorStoreSettings):
    retrieval_k: int = Field(default=12, ge=1, le=100)
    rerank_top_n: int = Field(default=5, ge=1, le=20)
    rerank_min_score: float = Field(default=0.3, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _top_n_within_k(self) -> "RetrievalSettings":
        if self.rerank_top_n > self.retrieval_k:
            raise ValueError(
                f"RERANK_TOP_N ({self.rerank_top_n}) cannot exceed "
                f"RETRIEVAL_K ({self.retrieval_k})"
            )
        return self


@lru_cache(maxsize=1)
def get_retrieval_settings() -> RetrievalSettings:
    return load_settings(RetrievalSettings)
