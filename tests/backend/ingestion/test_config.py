"""Ingestion settings: defaults, .env overrides, and no API keys required."""

from pathlib import Path

from backend.core.settings import PROJECT_ROOT
from backend.ingestion.config import IngestionSettings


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
