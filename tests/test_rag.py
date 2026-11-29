import chromadb

from app.config import settings
from app.rag.chunking import chunk_text
from app.rag.loader import load_directory, parse_frontmatter
from app.rag.store import VisaStore


def test_chunks_respect_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(10))
    chunks = chunk_text(text, chunk_size=500, overlap=80)
    assert len(chunks) > 1
    assert all(len(c) <= 500 + 80 + 2 for c in chunks)
    # consecutive chunks share overlapping text
    assert chunks[0][-40:].split()[-1] in chunks[1]


def test_long_paragraph_is_split():
    chunks = chunk_text("Sentence number one. " * 200, chunk_size=300, overlap=50)
    assert len(chunks) > 5


def test_empty_text():
    assert chunk_text("   \n\n  ") == []


def test_frontmatter():
    meta, body = parse_frontmatter("---\ntitle: Japan\ncountry: japan\n---\n# Hello")
    assert meta == {"title": "Japan", "country": "japan"}
    assert body == "# Hello"


def test_sample_docs_have_metadata():
    pages = load_directory(settings.docs_dir)
    assert len(pages) >= 10
    assert {p.metadata["country"] for p in pages} >= {"japan", "schengen", "uk", "general"}


def test_ingest_and_search(embedder):
    store = VisaStore(embedder=embedder, client=chromadb.EphemeralClient())
    n = store.ingest_directory(settings.docs_dir)
    assert n == store.count() > 10
    # idempotent re-ingest
    store.ingest_directory(settings.docs_dir)
    assert store.count() == n

    hits = store.search("Indian nationals JAPAN eVISA tourist", country="japan")
    # a country search returns only that country's docs (no corporate policy leaking in)
    assert hits and all(h.country == "japan" for h in hits)
    assert any("eVISA" in h.text for h in hits)
    assert "japan_entry_requirements.md" in hits[0].citation()

    # policy questions search the "general" docs
    policy = store.search("hotel limit per night", country="general")
    assert policy and all(h.country == "general" for h in policy)

    # unknown country falls back to an unfiltered search
    assert store.search("hotel limit per night", country="atlantis")
