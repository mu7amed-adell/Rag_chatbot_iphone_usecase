"""Dense retrieval over the Qdrant collection: the recall stage before re-ranking."""

from __future__ import annotations

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from app.config import Settings
from app.embeddings import get_embeddings


class DenseRetriever(BaseRetriever):
    """Top-k cosine search; the similarity score is kept as metadata["dense_score"]."""

    store: QdrantVectorStore
    k: int

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        docs = []
        for doc, score in self.store.similarity_search_with_score(query, k=self.k):
            doc.metadata["dense_score"] = score
            docs.append(doc)
        return docs


def get_vector_store(settings: Settings) -> QdrantVectorStore:
    """Connect to the collection; fails at startup if it is missing or its dimension differs."""
    client = QdrantClient(url=str(settings.qdrant_url), api_key=settings.qdrant_api_key.get_secret_value(), timeout=30)
    return QdrantVectorStore(client=client, collection_name=settings.qdrant_collection, embedding=get_embeddings(settings))


def get_retriever(settings: Settings) -> DenseRetriever:
    return DenseRetriever(store=get_vector_store(settings), k=settings.retrieval_k)
