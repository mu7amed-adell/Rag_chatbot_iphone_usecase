"""Exact token counts with a model's own Hugging Face tokenizer."""

from __future__ import annotations

from functools import lru_cache

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from backend.core.settings import use_hf_token
from backend.ingestion.config import get_ingestion_settings


@lru_cache(maxsize=4)
def get_tokenizer(name: str) -> Tokenizer:
    """Load the tokenizer of Hugging Face repo `name`, cached in HF_CACHE_DIR."""
    settings = get_ingestion_settings()
    use_hf_token(settings)
    path = hf_hub_download(repo_id=name, filename="tokenizer.json", cache_dir=settings.hf_cache_dir)
    tok = Tokenizer.from_file(path)
    # Truncation would cap counts and hide exactly the oversized chunks we look for.
    tok.no_truncation()
    tok.no_padding()
    return tok


def count_tokens(text: str, name: str) -> int:
    """Number of tokens model `name` will see for `text`, special tokens included."""
    return len(get_tokenizer(name).encode(text, add_special_tokens=True).ids)
