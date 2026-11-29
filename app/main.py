"""FastAPI entry point: `uvicorn app.main:app --reload`."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import settings

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("trip_pilot")

STATIC = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    user_id: str = "anonymous"


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    sources: list[dict]
    trip: dict
    metrics: dict


def _auto_ingest() -> None:
    from app.rag.store import get_store

    store = get_store()
    if store.count() == 0 and settings.docs_dir.exists():
        logger.info("Vector store empty, ingesting %s", settings.docs_dir)
        store.ingest_directory(settings.docs_dir)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.auto_ingest:
        try:
            _auto_ingest()
        except Exception:  # noqa: BLE001 - keep serving; visa answers will report no results
            logger.exception("Auto-ingest failed")
    if not hasattr(app.state, "service"):
        from app.service import TripPilotService

        app.state.service = TripPilotService()
    yield


app = FastAPI(title="TripPilot", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "model": settings.model}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    try:
        result = await app.state.service.chat(req.message, user_id=req.user_id, session_id=req.session_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("chat failed")
        raise HTTPException(status_code=502, detail=f"Agent error: {type(exc).__name__}") from exc
    return ChatResponse(reply=result.reply, session_id=result.session_id, sources=result.sources,
                        trip=result.trip, metrics=result.metrics.to_dict())


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
