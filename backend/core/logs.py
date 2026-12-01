"""Logging setup shared by the entry points."""

from __future__ import annotations

import logging

# Their per-request INFO lines include full endpoint URLs (e.g. the Qdrant cluster).
NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "huggingface_hub")


def quiet_http_logs() -> None:
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
