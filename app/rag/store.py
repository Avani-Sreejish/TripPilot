"""ChromaDB-backed vector store: ingest chunks and retrieve top-k passages with citations."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb

from app.config import settings
from app.rag.chunking import chunk_text
from app.rag.embeddings import Embedder, embed_texts
from app.rag.loader import load_directory

logger = logging.getLogger(__name__)


@dataclass
class Passage:
    text: str
    source: str
    title: str
    country: str
    page: int
    url: str
    score: float  # cosine similarity, higher is better

    def citation(self) -> str:
        page = f", p.{self.page}" if self.page and self.source.endswith(".pdf") else ""
        return f"{self.title} ({self.source}{page})"


class VisaStore:
    def __init__(self, path: Path | None = None, embedder: Embedder = embed_texts,
                 client: chromadb.ClientAPI | None = None):
        self._client = client or chromadb.PersistentClient(path=str(path or settings.chroma_dir))
        self._collection = self._client.get_or_create_collection(
            settings.collection, metadata={"hnsw:space": "cosine"}
        )
        self._embed = embedder

    def count(self) -> int:
        return self._collection.count()

    def ingest_directory(self, directory: Path) -> int:
        pages = load_directory(directory)
        ids, docs, metas = [], [], []
        for page in pages:
            for i, chunk in enumerate(chunk_text(page.text, settings.chunk_size, settings.chunk_overlap)):
                meta = {
                    "source": page.metadata.get("source", ""),
                    "title": page.metadata.get("title", ""),
                    "country": page.metadata.get("country", ""),
                    "page": int(page.metadata.get("page", 1)),
                    "url": page.metadata.get("source_url", ""),
                    "chunk": i,
                }
                # Deterministic ids make re-ingesting idempotent (upsert, no duplicates).
                key = f"{meta['source']}:{meta['page']}:{i}:{chunk}"
                ids.append(hashlib.sha1(key.encode()).hexdigest())
                docs.append(chunk)
                metas.append(meta)
        if not docs:
            return 0
        vectors = self._embed(docs, "RETRIEVAL_DOCUMENT")
        self._collection.upsert(ids=ids, documents=docs, embeddings=vectors, metadatas=metas)
        logger.info("Ingested %d chunks from %d pages", len(docs), len(pages))
        return len(docs)

    def search(self, query: str, k: int | None = None, country: str | None = None) -> list[Passage]:
        if self.count() == 0:
            return []
        vector = self._embed([query], "RETRIEVAL_QUERY")[0]
        where = None
        if country:
            # Only that country's documents. Corporate policy docs are searched with
            # country="general", so they don't leak into personal trip answers.
            where = {"country": country.lower()}
        result = self._collection.query(
            query_embeddings=[vector], n_results=k or settings.top_k, where=where,
        )
        passages = []
        for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
            passages.append(Passage(
                text=doc, source=meta.get("source", ""), title=meta.get("title", ""),
                country=meta.get("country", ""), page=int(meta.get("page", 1)),
                url=meta.get("url", ""), score=round(1 - dist, 4),
            ))
        # Filtered search found nothing (unknown country name) -> retry unfiltered.
        if not passages and country:
            return self.search(query, k, None)
        return passages


@lru_cache(maxsize=1)
def get_store() -> VisaStore:
    return VisaStore()
