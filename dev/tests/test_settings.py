"""Settings: the app fails fast and never leaks secrets; ingestion needs no keys for offline steps."""

from pathlib import Path

import pytest

from backend.settings import PROJECT_ROOT, IngestionSettings
from backend.settings import AppSettings as Settings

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


# --- ingestion settings ---


def test_defaults_without_any_env(monkeypatch):
    for key in ("EMBEDDING_MODEL", "RERANK_MODEL", "HF_CACHE_DIR", "QDRANT_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    s = IngestionSettings(_env_file=None)
    assert s.embedding_model == "BAAI/bge-base-en-v1.5"
    assert s.hf_cache_dir == PROJECT_ROOT / ".cache" / "huggingface"


def test_relative_cache_dir_is_anchored_to_project_root(monkeypatch):
    monkeypatch.setenv("HF_CACHE_DIR", "tmp/hf")
    assert IngestionSettings(_env_file=None).hf_cache_dir == PROJECT_ROOT / "tmp" / "hf"


def test_absolute_cache_dir_is_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_CACHE_DIR", str(tmp_path))
    assert IngestionSettings(_env_file=None).hf_cache_dir == Path(tmp_path)


def test_rerank_model_shares_the_app_variable(monkeypatch):
    monkeypatch.setenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    assert IngestionSettings(_env_file=None).rerank_model == "Xenova/ms-marco-MiniLM-L-6-v2"
