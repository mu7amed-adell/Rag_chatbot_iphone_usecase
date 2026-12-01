"""All settings, read from .env: AppSettings for the chatbot, IngestionSettings for the offline pipeline."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import TypeVar

from pydantic import Field, HttpUrl, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _SharedSettings(BaseSettings):
    """Models and collection both sides must agree on."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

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
    qdrant_collection: str = "iphone_user_guide_use_case"

    @field_validator("model_cache_dir")
    @classmethod
    def _anchor_to_project(cls, v: Path) -> Path:
        return v if v.is_absolute() else PROJECT_ROOT / v


class AppSettings(_SharedSettings):
    """The chatbot: Qdrant and OpenRouter keys are required."""

    qdrant_url: HttpUrl
    qdrant_api_key: SecretStr

    openrouter_api_key: SecretStr
    openrouter_base_url: HttpUrl = HttpUrl("https://openrouter.ai/api/v1")
    chat_model: str = "openai/gpt-4o-mini"
    chat_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # Earlier messages shown when rewriting a follow-up question (3 user/assistant exchanges).
    history_messages: int = Field(default=6, ge=0, le=50)

    retrieval_k: int = Field(default=12, ge=1, le=100)
    rerank_top_n: int = Field(default=5, ge=1, le=20)
    # Low on purpose: it only filters out the irrelevant (off-topic text scores ~0.003); the verified quotes
    # decide whether to answer. At 0.3 it refused answerable questions worded unlike the guide (0.08).
    rerank_min_score: float = Field(default=0.05, ge=0.0, le=1.0)

    # Optional LangSmith tracing; off by default so the app runs without a LangSmith account.
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "iphone-guide-rag"
    langsmith_endpoint: HttpUrl = HttpUrl("https://api.smith.langchain.com")

    # 0.0.0.0 so the UI is reachable from outside the Docker container.
    ui_host: str = "0.0.0.0"
    ui_port: int = Field(default=8000, ge=1, le=65535)

    @model_validator(mode="after")
    def _consistent(self) -> "AppSettings":
        if self.rerank_top_n > self.retrieval_k:
            raise ValueError(f"RERANK_TOP_N ({self.rerank_top_n}) cannot exceed RETRIEVAL_K ({self.retrieval_k})")
        if self.langsmith_tracing and not (self.langsmith_api_key and self.langsmith_api_key.get_secret_value()):
            raise ValueError("LANGSMITH_TRACING=true requires LANGSMITH_API_KEY")
        return self


class IngestionSettings(_SharedSettings):
    """The offline pipeline. Qdrant keys are optional so parsing and chunking run without any key."""

    qdrant_url: HttpUrl | None = None
    qdrant_api_key: SecretStr | None = None

    hf_cache_dir: Path = Path(".cache/huggingface")
    pdf_path: Path = Path("data/iphone_user_guide.pdf")
    embed_batch_size: int = Field(default=64, ge=1, le=512)

    # 400 leaves ~110 of the re-ranker's 512 tokens for the query.
    max_chunk_tokens: int = Field(default=400, ge=50, le=8192)
    min_chunk_tokens: int = Field(default=50, ge=0)
    overlap_tokens: int = Field(default=60, ge=0)

    @field_validator("hf_cache_dir", "pdf_path")
    @classmethod
    def _anchor_paths(cls, v: Path) -> Path:
        return v if v.is_absolute() else PROJECT_ROOT / v

    @model_validator(mode="after")
    def _sizes_consistent(self) -> "IngestionSettings":
        if not self.min_chunk_tokens < self.max_chunk_tokens:
            raise ValueError("MIN_CHUNK_TOKENS must be smaller than MAX_CHUNK_TOKENS")
        if self.overlap_tokens >= self.max_chunk_tokens // 2:
            raise ValueError("OVERLAP_TOKENS must be under half of MAX_CHUNK_TOKENS")
        return self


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
def get_app_settings() -> AppSettings:
    return load_settings(AppSettings)


@lru_cache(maxsize=1)
def get_ingestion_settings() -> IngestionSettings:
    return load_settings(IngestionSettings)


def use_hf_token(settings: _SharedSettings) -> None:
    """Expose HF_TOKEN to Hugging Face downloads, which read it from the environment."""
    token = settings.hf_token.get_secret_value() if settings.hf_token else ""
    if token and "HF_TOKEN" not in os.environ:
        os.environ["HF_TOKEN"] = token
