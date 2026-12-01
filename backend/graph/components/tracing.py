"""LangSmith tracing, switched on from the settings."""

from __future__ import annotations

import os

from backend.graph.config import GraphSettings


def enable_tracing(settings: GraphSettings) -> bool:
    """Expose the LangSmith settings to LangChain, which reads them only from the environment."""
    if not settings.langsmith_tracing:
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = str(settings.langsmith_endpoint).rstrip("/")
    return True
