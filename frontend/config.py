"""UI server settings, read from the same .env as the backend."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings

from backend.core.settings import ENV_CONFIG, load_settings


class FrontendSettings(BaseSettings):
    model_config = ENV_CONFIG

    # 0.0.0.0 so the server is reachable from outside the Docker container.
    ui_host: str = "0.0.0.0"
    ui_port: int = Field(default=8000, ge=1, le=65535)


@lru_cache(maxsize=1)
def get_frontend_settings() -> FrontendSettings:
    return load_settings(FrontendSettings)
