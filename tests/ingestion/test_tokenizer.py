"""Token counting tests; skipped when the tokenizer cannot be downloaded."""

import pytest

from ingestion.config import get_ingestion_settings
from ingestion.tokenizer import EMBEDDING_MAX_TOKENS, count_tokens, get_tokenizer

try:
    get_tokenizer()
except Exception:  # pragma: no cover - network dependent
    pytest.skip("bge-m3 tokenizer not available", allow_module_level=True)


def test_counts_include_special_tokens():
    assert count_tokens("") == 2  # <s> and </s>


def test_long_text_is_counted_in_full_not_truncated():
    text = "Press and hold the Sleep/Wake button. " * 2000
    assert count_tokens(text) > EMBEDDING_MAX_TOKENS


def test_reranker_shares_the_embedding_tokenizer():
    text = "Turn iPhone off. Press and hold the Sleep/Wake button until the slider appears."
    assert get_tokenizer().encode(text).ids == get_tokenizer(get_ingestion_settings().rerank_model).encode(text).ids
