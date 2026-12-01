"""Runtime settings from environment variables, validated once at startup."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from pydantic import Field, HttpUrl, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    openrouter_api_key: SecretStr
    openrouter_base_url: HttpUrl = HttpUrl("https://openrouter.ai/api/v1")

    qdrant_url: HttpUrl
    qdrant_api_key: SecretStr
    qdrant_collection: str = "iphone_user_guide_use_case"

    # Must match the ingestion model: vectors are only comparable within one embedding space.
    embedding_model: str = "baai/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-base"
    # Relative to the working directory; the Docker image pre-downloads the model to the same place.
    rerank_cache_dir: Path = Path(".cache/fastembed")
    chat_model: str = "openai/gpt-4o-mini"
    chat_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    retrieval_k: int = Field(default=12, ge=1, le=100)
    rerank_top_n: int = Field(default=5, ge=1, le=20)
    rerank_min_score: float = Field(default=0.3, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _top_n_within_k(self) -> "Settings":
        if self.rerank_top_n > self.retrieval_k:
            raise ValueError(
                f"RERANK_TOP_N ({self.rerank_top_n}) cannot exceed "
                f"RETRIEVAL_K ({self.retrieval_k})"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and validate settings once; exit with a readable error if invalid."""
    try:
        return Settings()  # type: ignore[call-arg]  # values come from the env
    except ValidationError as exc:
        lines = ["Invalid configuration - check your .env file (see .env.example):"]
        for err in exc.errors():
            name = ".".join(str(p) for p in err["loc"]).upper() or "SETTINGS"
            lines.append(f"  - {name}: {err['msg']}")
        sys.exit("\n".join(lines))
