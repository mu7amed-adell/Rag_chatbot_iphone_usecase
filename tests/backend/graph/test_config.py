"""Configuration must fail fast and never leak secrets."""

import pytest

from backend.graph.config import GraphSettings as Settings

REQUIRED = {
    "OPENROUTER_API_KEY": "sk-or-v1-test",
    "QDRANT_URL": "https://example.cloud.qdrant.io",
    "QDRANT_API_KEY": "qdrant-test",
}


@pytest.fixture
def env(monkeypatch):
    for key, value in REQUIRED.items():
        monkeypatch.setenv(key, value)
    return monkeypatch


def test_loads_with_required_vars_and_defaults(env):
    s = Settings(_env_file=None)
    assert s.embedding_model == "BAAI/bge-base-en-v1.5"
    assert s.retrieval_k == 12 and s.rerank_top_n == 5


def test_missing_required_var_is_reported(monkeypatch):
    for key in REQUIRED:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(Exception) as exc:
        Settings(_env_file=None)
    assert "openrouter_api_key" in str(exc.value)


def test_secrets_are_masked(env):
    s = Settings(_env_file=None)
    assert "sk-or-v1-test" not in repr(s)
    assert s.openrouter_api_key.get_secret_value() == "sk-or-v1-test"


def test_top_n_cannot_exceed_k(env):
    env.setenv("RETRIEVAL_K", "3")
    env.setenv("RERANK_TOP_N", "5")
    with pytest.raises(Exception, match="RERANK_TOP_N"):
        Settings(_env_file=None)


def test_score_threshold_out_of_range_rejected(env):
    env.setenv("RERANK_MIN_SCORE", "1.5")
    with pytest.raises(Exception):
        Settings(_env_file=None)
