"""Session-state tool: stores the user's trip constraints so every agent (and later turns) can use them."""

from __future__ import annotations

from datetime import datetime

from google.adk.tools import ToolContext


def save_trip_details(destination: str, start_date: str, end_date: str, tool_context: ToolContext,
                      origin: str = "", budget_usd: float = 0, nationality: str = "",
                      travelers: int = 0, interests: str = "") -> dict:
    """Save or update the trip constraints for this conversation.

    Call this whenever the user states or changes trip details. Fields you omit
    keep their previously saved values.

    Args:
        destination: Destination city or country, e.g. "Tokyo, Japan".
        start_date: First day of the trip, YYYY-MM-DD.
        end_date: Last day of the trip, YYYY-MM-DD.
        origin: Departure city or IATA code, e.g. "SFO".
        budget_usd: Total budget in USD for all travelers (0 = unknown).
        nationality: Traveler passport nationality, e.g. "Indian", "US".
        travelers: Number of travelers (0 = keep the saved value, default 1).
        interests: Free-text interests, e.g. "food, temples, hiking".

    Returns:
        The saved trip, including the computed number of days.
    """
    try:
        start = datetime.strptime(start_date, "%Y-%m-%d").date()
        end = datetime.strptime(end_date, "%Y-%m-%d").date()
    except ValueError:
        return {"status": "error", "error": "Dates must be YYYY-MM-DD."}
    if end < start:
        return {"status": "error", "error": "end_date is before start_date."}

    trip = dict(tool_context.state.get("trip", {}))
    trip.update({"destination": destination, "start_date": start_date, "end_date": end_date,
                 "days": (end - start).days + 1})
    optional = {"origin": origin, "budget_usd": budget_usd, "nationality": nationality,
                "travelers": travelers if travelers > 0 else None,
                "interests": interests}
    trip.update({k: v for k, v in optional.items() if v})
    trip.setdefault("travelers", 1)
    tool_context.state["trip"] = trip
    return {"status": "ok", "trip": trip}
