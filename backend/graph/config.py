"""Graph settings: the chat model on OpenRouter, on top of the retrieval settings."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, HttpUrl, SecretStr

from backend.core.settings import load_settings
from backend.retrieval.config import RetrievalSettings


class GraphSettings(RetrievalSettings):
    openrouter_api_key: SecretStr
    openrouter_base_url: HttpUrl = HttpUrl("https://openrouter.ai/api/v1")
    chat_model: str = "openai/gpt-4o-mini"
    chat_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # Earlier messages shown when rewriting a follow-up question (3 user/assistant exchanges).
    history_messages: int = Field(default=6, ge=0, le=50)


@lru_cache(maxsize=1)
def get_graph_settings() -> GraphSettings:
    """Load and validate once; exit with a readable error if invalid."""
    return load_settings(GraphSettings)
