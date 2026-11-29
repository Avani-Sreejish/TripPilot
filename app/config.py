"""Central configuration. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = "trip_pilot"

    # LLM used by every agent. Override per deployment with TRIPPILOT_MODEL.
    model: str = field(default_factory=lambda: os.getenv("TRIPPILOT_MODEL", "gemini-3.8-flash"))

    # Embeddings. text-embedding-005 is the Vertex AI model; when using a
    # Gemini API key instead of Vertex, set TRIPPILOT_EMBEDDING_MODEL=gemini-embedding-001.
    embedding_model: str = field(
        default_factory=lambda: os.getenv("TRIPPILOT_EMBEDDING_MODEL", "text-embedding-005")
    )
    embedding_batch_size: int = field(
        default_factory=lambda: int(os.getenv("TRIPPILOT_EMBEDDING_BATCH", "50"))
    )

    # Vector store
    chroma_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CHROMA_DIR", PROJECT_ROOT / "data" / "chroma"))
    )
    collection: str = "visa_docs"
    docs_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DOCS_DIR", PROJECT_ROOT / "data" / "visa_docs"))
    )
    top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "4")))
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Client-side throttle: max LLM calls per minute (0 = off). The Gemini free
    # tier allows ~15/min per model, so set LLM_RPM=14 when using a free API key.
    llm_rpm: int = field(default_factory=lambda: int(os.getenv("LLM_RPM", "0")))

    # Self-reflection loop
    max_review_rounds: int = field(
        default_factory=lambda: int(os.getenv("MAX_REVIEW_ROUNDS", "3"))
    )

    # Cost estimation, USD per 1M tokens. Defaults are Gemini 2.5 Flash list
    # prices; update them if you change the model or prices change.
    price_input_per_m: float = field(
        default_factory=lambda: float(os.getenv("PRICE_INPUT_PER_M", "0.30"))
    )
    price_output_per_m: float = field(
        default_factory=lambda: float(os.getenv("PRICE_OUTPUT_PER_M", "2.50"))
    )

    # Sessions: leave empty for in-memory sessions, or set e.g.
    # sqlite+aiosqlite:///data/sessions.db (needs `pip install google-adk[db]`).
    session_db_url: str = field(default_factory=lambda: os.getenv("SESSION_DB_URL", ""))

    # Ingest data/visa_docs on startup when the vector store is empty (handy on Cloud Run).
    auto_ingest: bool = field(default_factory=lambda: _env_bool("AUTO_INGEST", True))

    metrics_log: Path = field(
        default_factory=lambda: Path(os.getenv("METRICS_LOG", PROJECT_ROOT / "logs" / "requests.jsonl"))
    )


settings = Settings()
