"""Local embeddings (FastEmbed, ONNX), shared by ingestion and retrieval so both use the same vector space."""

from __future__ import annotations

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, ConfigDict

from backend.core.settings import ModelSettings, use_hf_token


class LocalEmbeddings(BaseModel, Embeddings):
    """LangChain adapter around a FastEmbed model; queries get the model's instruction prefix."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: TextEmbedding
    query_prefix: str = ""
    batch_size: int = 64

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        query = f"{self.query_prefix} {text}" if self.query_prefix else text
        return self.embed_documents([query])[0]


def get_embeddings(settings: ModelSettings, batch_size: int = 64) -> LocalEmbeddings:
    """Load the model once; downloaded into MODEL_CACHE_DIR on first use."""
    use_hf_token(settings)
    model = TextEmbedding(model_name=settings.embedding_model, cache_dir=str(settings.model_cache_dir))
    return LocalEmbeddings(model=model, query_prefix=settings.query_prefix, batch_size=batch_size)
