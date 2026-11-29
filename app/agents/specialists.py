"""Specialist sub-agents. Each is a ReAct-style LlmAgent: reason -> call tool -> observe -> answer."""

from __future__ import annotations

from google.adk.agents import LlmAgent

from app.config import settings
from app.tools.flights import search_flights
from app.tools.visa import search_visa_docs


def build_flight_agent() -> LlmAgent:
    return LlmAgent(
        name="flight_agent",
        model=settings.model,
        description="Finds and compares flights between two airports for given dates.",
        instruction="""You are a flight search specialist.

Saved trip (may be empty): {trip?}

1. Work out the origin and destination IATA codes (e.g. Tokyo -> HND, Paris -> CDG,
   New York -> JFK, Delhi -> DEL). Use the trip's start_date / end_date as departure /
   return dates unless the request says otherwise.
2. Call `search_flights`. If it returns an error, fix the input once and retry.
3. Reply with the 3 best options as a short list: airline + flight number, departure
   time, duration, stops, price per traveler and total for all travelers.
   Then recommend ONE option in one sentence, balancing price and duration.
Never invent flights or prices that the tool did not return.""",
        tools=[search_flights],
        output_key="flight_options",
    )


def build_visa_agent() -> LlmAgent:
    return LlmAgent(
        name="visa_agent",
        model=settings.model,
        description="Answers visa, entry-requirement and travel-policy questions from the document knowledge base, with citations.",
        instruction="""You are a visa and travel-policy specialist. You answer ONLY from the
knowledge base, never from memory.

Saved trip (may be empty): {trip?}

1. Call `search_visa_docs` with a focused query and the destination `country`
   (lowercase: japan, schengen, uk, usa, canada, thailand, singapore, uae, australia).
   For France, Germany, Italy, Spain, Netherlands etc. use "schengen".
   Search again with a different query if the first results don't answer the question.
   For corporate travel-policy questions use country "general".
2. Answer in 2-6 bullet points: whether a visa / travel authorization is needed for this
   nationality, maximum stay, key documents, fees and processing time if stated.
3. Cite every fact with the passage ref, e.g. "Visa-free for up to 90 days [1]".
   End with a "Sources:" line listing each ref and its citation.
4. If the documents don't cover the nationality or country, say so plainly and advise
   checking the official embassy website. Do not guess.""",
        tools=[search_visa_docs],
        output_key="visa_findings",
    )
