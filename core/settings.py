"""Settings shared by the app and the ingestion pipeline, loaded from .env."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import TypeVar

from pydantic import HttpUrl, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENV_CONFIG = SettingsConfigDict(
    env_file=PROJECT_ROOT / ".env",
    env_file_encoding="utf-8",
    case_sensitive=False,
    extra="ignore",
)


class ModelSettings(BaseSettings):
    """Which models are used. No secrets, so offline steps can load it without API keys."""

    model_config = ENV_CONFIG

    # Must match between ingestion and retrieval: vectors are only comparable within one embedding space.
    embedding_model: str = "baai/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-base"


class ServiceSettings(ModelSettings):
    """Connections to OpenRouter and Qdrant; API keys are required."""

    openrouter_api_key: SecretStr
    openrouter_base_url: HttpUrl = HttpUrl("https://openrouter.ai/api/v1")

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
def get_service_settings() -> ServiceSettings:
    return load_settings(ServiceSettings)
