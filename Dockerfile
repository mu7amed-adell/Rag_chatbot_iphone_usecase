# The chatbot: Chainlit UI + LangGraph RAG. Ingestion is run once, locally, and is not in the image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Non-root user, created before the models so no later chown has to copy them into a new layer.
RUN useradd --create-home appuser && chown appuser /app
USER appuser

# Bake both local models into the image, so the container starts without downloading.
# Retried because Hugging Face downloads occasionally fail.
COPY --chown=appuser backend/settings.py backend/__init__.py backend/
RUN for attempt in 1 2 3; do \
      python -c "from backend.settings import _SharedSettings as S; \
from fastembed import TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
s = S(); \
TextEmbedding(s.embedding_model, cache_dir=str(s.model_cache_dir)); \
TextCrossEncoder(s.rerank_model, cache_dir=str(s.model_cache_dir))" \
      && exit 0; \
      echo "Model download failed (attempt $attempt), retrying..."; sleep 10; \
    done; exit 1

# The models are in the image: load them from disk without asking Hugging Face for updates.
ENV HF_HUB_OFFLINE=1

COPY --chown=appuser backend/ backend/
COPY --chown=appuser frontend/ frontend/

EXPOSE 8000
CMD ["python", "-m", "frontend"]
