"""Shared Gemini model factory with retries for rate limits and transient errors."""

from __future__ import annotations

from google.adk.models import Gemini
from google.genai import types

from app.config import settings


def gemini() -> Gemini:
    return Gemini(
        model=settings.model,
        retry_options=types.HttpRetryOptions(
            attempts=6,
            initial_delay=4.0,
            max_delay=60.0,
            exp_base=2.0,
            http_status_codes=[429, 500, 502, 503, 504],
        ),
    )
