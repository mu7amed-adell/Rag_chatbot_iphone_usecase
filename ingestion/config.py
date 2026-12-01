"""Ingestion settings from .env; separate from app settings so no API keys are required."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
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

    @field_validator("hf_cache_dir")
    @classmethod
    def _anchor_to_project(cls, v: Path) -> Path:
        return v if v.is_absolute() else PROJECT_ROOT / v


@lru_cache(maxsize=1)
def get_ingestion_settings() -> IngestionSettings:
    return IngestionSettings()
