"""Exact token counts with the bge-m3 tokenizer (shared with bge-reranker-base)."""

from __future__ import annotations

from functools import lru_cache

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from ingestion.config import get_ingestion_settings

# Model limits, not configuration. The re-ranker's 512 covers query + chunk.
EMBEDDING_MAX_TOKENS = 8192
RERANKER_MAX_TOKENS = 512


@lru_cache(maxsize=4)
def get_tokenizer(name: str | None = None) -> Tokenizer:
    """Load a tokenizer (default TOKENIZER_NAME), cached in HF_CACHE_DIR."""
    settings = get_ingestion_settings()
    path = hf_hub_download(
        repo_id=name or settings.tokenizer_name,
        filename="tokenizer.json",
        cache_dir=settings.hf_cache_dir,
    )
    tok = Tokenizer.from_file(path)
    # Truncation would cap counts and hide exactly the oversized chunks we look for.
    tok.no_truncation()
    tok.no_padding()
    return tok


def count_tokens(text: str, name: str | None = None) -> int:
    """Number of tokens the model will see for `text`, special tokens included."""
    return len(get_tokenizer(name).encode(text, add_special_tokens=True).ids)
