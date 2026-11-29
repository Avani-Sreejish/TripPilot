"""Text embeddings through the google-genai SDK (Vertex AI or Gemini API key)."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Protocol

from app.config import settings


class Embedder(Protocol):
    def __call__(self, texts: list[str], task_type: str) -> list[list[float]]: ...


@lru_cache(maxsize=1)
def _client():
    from google import genai

    # Reads GOOGLE_GENAI_USE_VERTEXAI / GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION
    # or GOOGLE_API_KEY from the environment, the same way ADK does.
    return genai.Client()


def _batch_size() -> int:
    # gemini-embedding-001 on Vertex AI accepts a single input per request.
    uses_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true"}
    if uses_vertex and settings.embedding_model.startswith("gemini-embedding"):
        return 1
    return settings.embedding_batch_size


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Embed texts. Use RETRIEVAL_DOCUMENT for chunks and RETRIEVAL_QUERY for queries."""
    from google.genai import types

    client = _client()
    size = _batch_size()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), size):
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=texts[start:start + size],
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=768),
        )
        vectors.extend(list(e.values) for e in response.embeddings)
    return vectors
