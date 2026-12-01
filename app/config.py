"""Chatbot settings: re-ranking, chat model and retrieval sizes, on top of the shared service settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator

from core.settings import ServiceSettings, load_settings


class AppSettings(ServiceSettings):
    # Relative to the working directory; the Docker image pre-downloads the model to the same place.
    rerank_cache_dir: Path = Path(".cache/fastembed")
    chat_model: str = "openai/gpt-4o-mini"
    chat_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    retrieval_k: int = Field(default=12, ge=1, le=100)
    rerank_top_n: int = Field(default=5, ge=1, le=20)
    rerank_min_score: float = Field(default=0.3, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _top_n_within_k(self) -> "AppSettings":
        if self.rerank_top_n > self.retrieval_k:
            raise ValueError(
                f"RERANK_TOP_N ({self.rerank_top_n}) cannot exceed "
                f"RETRIEVAL_K ({self.retrieval_k})"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Load and validate once; exit with a readable error if invalid."""
    return load_settings(AppSettings)
