"""Wraps the ADK Runner: sessions across turns, metrics, and returning sources."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date

from google.adk.agents import BaseAgent
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService, InMemorySessionService
from google.genai import types

from app.agents import build_root_agent
from app.config import settings
from app.tracing import MetricsPlugin, RateLimitPlugin, RequestMetrics, end_request, start_request


@dataclass
class ChatResult:
    reply: str
    session_id: str
    metrics: RequestMetrics
    sources: list[dict] = field(default_factory=list)
    trip: dict = field(default_factory=dict)


def _make_session_service() -> BaseSessionService:
    if settings.session_db_url:
        from google.adk.sessions import DatabaseSessionService

        return DatabaseSessionService(db_url=settings.session_db_url)
    return InMemorySessionService()


class TripPilotService:
    def __init__(self, agent: BaseAgent | None = None, session_service: BaseSessionService | None = None):
        self.session_service = session_service or _make_session_service()
        self.runner = Runner(
            app_name=settings.app_name,
            agent=agent or build_root_agent(),
            session_service=self.session_service,
            plugins=[MetricsPlugin()] + ([RateLimitPlugin(settings.llm_rpm)] if settings.llm_rpm else []),
        )

    async def _ensure_session(self, user_id: str, session_id: str | None) -> str:
        if session_id:
            existing = await self.session_service.get_session(
                app_name=settings.app_name, user_id=user_id, session_id=session_id)
            if existing:
                return session_id
        session = await self.session_service.create_session(
            app_name=settings.app_name, user_id=user_id, session_id=session_id or uuid.uuid4().hex)
        return session.id

    async def chat(self, message: str, user_id: str = "anonymous", session_id: str | None = None) -> ChatResult:
        session_id = await self._ensure_session(user_id, session_id)
        metrics, token = start_request(session_id)
        reply_parts: list[str] = []
        try:
            async for event in self.runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=types.Content(role="user", parts=[types.Part(text=message)]),
                # Sources are per-turn; clear them and refresh today's date.
                state_delta={"current_date": date.today().isoformat(), "sources": []},
            ):
                if event.is_final_response() and event.content and event.content.parts:
                    reply_parts += [p.text for p in event.content.parts if p.text and not p.thought]
        finally:
            end_request(metrics, token)

        session = await self.session_service.get_session(
            app_name=settings.app_name, user_id=user_id, session_id=session_id)
        state = session.state if session else {}
        return ChatResult(
            reply="\n".join(reply_parts).strip() or "Sorry, I couldn't generate a response.",
            session_id=session_id,
            metrics=metrics,
            sources=list(state.get("sources") or []),
            trip=dict(state.get("trip") or {}),
        )
