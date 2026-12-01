"""Cross-encoder re-ranking with a local FastEmbed model: the precision stage after retrieval."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from fastembed.rerank.cross_encoder import TextCrossEncoder
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import ConfigDict

from app.config import AppSettings


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class FastEmbedReranker(BaseDocumentCompressor):
    """Scores (query, chunk) pairs jointly; keeps the top_n with metadata["rerank_score"] in 0-1."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    encoder: TextCrossEncoder
    top_n: int

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        if not documents:
            return []
        logits = self.encoder.rerank(query, [d.page_content for d in documents])
        # Raw logits are unbounded; the sigmoid makes a fixed relevance threshold meaningful.
        for doc, logit in zip(documents, logits):
            doc.metadata["rerank_score"] = _sigmoid(logit)
        ranked = sorted(documents, key=lambda d: d.metadata["rerank_score"], reverse=True)
        return ranked[: self.top_n]


def get_reranker(settings: AppSettings) -> FastEmbedReranker:
    """Load the model once (from the cache dir; downloaded on first use)."""
    encoder = TextCrossEncoder(model_name=settings.rerank_model, cache_dir=str(Path(settings.rerank_cache_dir)))
    return FastEmbedReranker(encoder=encoder, top_n=settings.rerank_top_n)
