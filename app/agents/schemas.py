"""Structured outputs for the planning loop. Structured output lets the review gate
check budget and dates deterministically instead of trusting an LLM's arithmetic."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DayPlan(BaseModel):
    day: int = Field(description="1-based day number")
    date: str = Field(description="YYYY-MM-DD")
    title: str
    activities: list[str]
    est_cost_usd: float = Field(description="Estimated spend this day for ALL travelers: lodging, food, transport, tickets")


class ItineraryPlan(BaseModel):
    summary: str = Field(description="2-3 sentence overview of the trip")
    flight: str = Field(description="Chosen flight, or 'not booked' if no flight data")
    flight_cost_usd: float = Field(description="Total flight cost for ALL travelers, 0 if none")
    days: list[DayPlan]
    total_cost_usd: float = Field(description="flight_cost_usd + sum of every day's est_cost_usd")
    visa_notes: list[str] = Field(description="Entry requirements the traveler must act on, with [n] citations")
    assumptions: list[str] = Field(default_factory=list)


class Critique(BaseModel):
    approved: bool = Field(description="True only if there are no blocking issues")
    issues: list[str] = Field(default_factory=list, description="Concrete, fixable problems")
