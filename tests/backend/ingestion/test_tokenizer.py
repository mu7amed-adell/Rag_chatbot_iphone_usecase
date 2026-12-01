"""Token counting tests; skipped when the tokenizers cannot be downloaded."""

import pytest

from backend.ingestion.config import get_ingestion_settings
from backend.ingestion.chunking.tokenizer import count_tokens, get_tokenizer

SETTINGS = get_ingestion_settings()

try:
    get_tokenizer(SETTINGS.rerank_model)
    get_tokenizer(SETTINGS.embedding_model)
except Exception:  # pragma: no cover - network dependent
    pytest.skip("tokenizers not available", allow_module_level=True)


def test_counts_include_special_tokens():
    assert count_tokens("", SETTINGS.rerank_model) == 2  # <s> and </s>
    assert count_tokens("", SETTINGS.embedding_model) == 2  # [CLS] and [SEP]


def test_long_text_is_counted_in_full_not_truncated():
    text = "Press and hold the Sleep/Wake button. " * 2000
    assert count_tokens(text, SETTINGS.embedding_model) > SETTINGS.embedding_max_tokens
