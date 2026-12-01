"""Ingestion settings from .env; separate from app settings so no API keys are required."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class IngestionSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    tokenizer_name: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-base"
    hf_cache_dir: Path = Path(".cache/huggingface")
    pdf_path: Path = Path("data/iphone_user_guide.pdf")
    embed_batch_size: int = Field(default=64, ge=1, le=512)

    # 400 leaves ~110 of the re-ranker's 512 tokens for the query.
    max_chunk_tokens: int = Field(default=400, ge=50, le=8192)
    min_chunk_tokens: int = Field(default=50, ge=0)
    overlap_tokens: int = Field(default=60, ge=0)

    @field_validator("hf_cache_dir", "pdf_path")
    @classmethod
    def _anchor_to_project(cls, v: Path) -> Path:
        return v if v.is_absolute() else PROJECT_ROOT / v

    @model_validator(mode="after")
    def _sizes_consistent(self) -> "IngestionSettings":
        if not self.min_chunk_tokens < self.max_chunk_tokens:
            raise ValueError("MIN_CHUNK_TOKENS must be smaller than MAX_CHUNK_TOKENS")
        if self.overlap_tokens >= self.max_chunk_tokens // 2:
            raise ValueError("OVERLAP_TOKENS must be under half of MAX_CHUNK_TOKENS")
        return self


@lru_cache(maxsize=1)
def get_ingestion_settings() -> IngestionSettings:
    return IngestionSettings()
