"""Chat model client (OpenRouter, OpenAI-compatible API)."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from backend.graph.config import GraphSettings


def get_llm(settings: GraphSettings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.chat_model,
        base_url=str(settings.openrouter_base_url),
        api_key=settings.openrouter_api_key.get_secret_value(),
        temperature=settings.chat_temperature,
        timeout=60,
        max_retries=2,
    )
