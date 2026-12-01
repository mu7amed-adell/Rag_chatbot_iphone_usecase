"""Settings shared by the app and the ingestion pipeline, loaded from .env."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import TypeVar

from pydantic import Field, HttpUrl, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_CONFIG = SettingsConfigDict(
    env_file=PROJECT_ROOT / ".env",
    env_file_encoding="utf-8",
    case_sensitive=False,
    extra="ignore",
)


class ModelSettings(BaseSettings):
    """Local models (run with FastEmbed). No required secrets, so offline steps load it without API keys."""

    model_config = ENV_CONFIG

    # Must match between ingestion and retrieval: vectors are only comparable within one embedding space.
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    # Input limit of the embedding model; longer text would be silently truncated.
    embedding_max_tokens: int = Field(default=512, ge=1)
    # bge v1.5 retrieves better when short queries carry this instruction (documents do not).
    query_prefix: str = "Represent this sentence for searching relevant passages:"
    rerank_model: str = "BAAI/bge-reranker-base"
    # Downloaded model weights; the Docker image pre-downloads them to the same place.
    model_cache_dir: Path = Path(".cache/fastembed")
    # Optional: authenticated Hugging Face downloads get higher rate limits.
    hf_token: SecretStr | None = None

    @field_validator("model_cache_dir")
    @classmethod
    def _anchor_to_project(cls, v: Path) -> Path:
        return v if v.is_absolute() else PROJECT_ROOT / v


def use_hf_token(settings: ModelSettings) -> None:
    """Expose HF_TOKEN to Hugging Face downloads, which read it from the environment."""
    token = settings.hf_token.get_secret_value() if settings.hf_token else ""
    if token and "HF_TOKEN" not in os.environ:
        os.environ["HF_TOKEN"] = token


class VectorStoreSettings(ModelSettings):
    """Connection to Qdrant Cloud; the API key is required."""

    qdrant_url: HttpUrl
    qdrant_api_key: SecretStr
    qdrant_collection: str = "iphone_user_guide_use_case"


S = TypeVar("S", bound=BaseSettings)


def load_settings(cls: type[S]) -> S:
    """Instantiate settings; exit with a readable list of problems if invalid."""
    try:
        return cls()
    except ValidationError as exc:
        lines = ["Invalid configuration - check your .env file (see .env.example):"]
        for err in exc.errors():
            name = ".".join(str(p) for p in err["loc"]).upper() or "SETTINGS"
            lines.append(f"  - {name}: {err['msg']}")
        sys.exit("\n".join(lines))


@lru_cache(maxsize=1)
def get_vector_store_settings() -> VectorStoreSettings:
    return load_settings(VectorStoreSettings)
