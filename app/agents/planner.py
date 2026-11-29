"""Itinerary planning with self-reflection.

    LoopAgent(max_iterations=N)
      1. itinerary_agent  -> draft_plan  (structured ItineraryPlan)
      2. critic_agent     -> critique    (LLM judge: visa rules, feasibility, interests)
      3. review_gate      -> deterministic checks (budget, dates, arithmetic) + critique;
                             approve and exit the loop, or write review_feedback and loop again.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from datetime import date, datetime
from typing import Any

from google.adk.agents import BaseAgent, InvocationContext, LlmAgent, LoopAgent
from google.adk.events import Event, EventActions
from google.genai import types
from pydantic import ValidationError

from app.agents.schemas import Critique, ItineraryPlan
from app.agents.llm import gemini
from app.config import settings

ITINERARY_INSTRUCTION = """You are an expert travel itinerary planner.

Trip constraints: {trip?}
Flight options found earlier: {flight_options?}
Visa / entry findings (with citations): {visa_findings?}
Reviewer feedback on your previous draft (fix EVERY point if present): {review_feedback?}

Build a realistic day-by-day itinerary:
- Exactly one entry per calendar day from start_date to end_date (inclusive), with correct dates.
- Match the traveler's interests; keep each day geographically sensible; 3-5 activities per day.
- est_cost_usd per day covers lodging, food, local transport and tickets for ALL travelers.
- Pick the best flight from the flight options (if any) and multiply by the number of travelers.
- total_cost_usd MUST equal flight_cost_usd + the sum of every day's est_cost_usd,
  and must stay within budget_usd when a budget is given. Choose cheaper options to fit.
- visa_notes: copy the actionable entry requirements from the visa findings, keeping their
  [n] citations. If there are no findings, add the note "Visa requirements not checked".
- List any assumptions you made (e.g. missing origin, guessed hotel class)."""

CRITIC_INSTRUCTION = """You are a strict travel-plan reviewer. Find problems; do not rewrite the plan.

Trip constraints: {trip?}
Visa / entry findings: {visa_findings?}
Draft plan: {draft_plan?}

Check:
1. Visa compliance: does the trip length exceed the allowed stay? Is a required visa,
   eTA/ETA or arrival card missing from visa_notes? Is application lead time realistic
   given the start_date?
2. Feasibility: unrealistic travel between cities in one day, closed-at-night attractions
   scheduled at night, an arrival day packed with activities after a long-haul flight.
3. Fit: ignores the traveler's stated interests or number of travelers.
Do NOT judge budget arithmetic or date coverage; those are checked by code.

Set approved=true if there are no blocking issues. Minor style preferences are not issues.
Each issue must be specific and actionable, e.g. "Day 3 visits Kyoto and Hiroshima; too far for one day"."""


def _as_model(value: Any, model: type) -> Any:
    if value is None or value == "":
        return None
    try:
        if isinstance(value, model):
            return value
        if isinstance(value, dict):
            return model.model_validate(value)
        return model.model_validate_json(str(value))
    except ValidationError:
        return None


def _to_date(value: Any) -> date | None:
    try:
        return datetime.strptime(str(value), "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def check_plan(plan: ItineraryPlan | None, trip: dict) -> list[str]:
    """Deterministic constraint checks the LLM critic shouldn't be trusted with."""
    if plan is None:
        return ["The planner did not return a valid structured plan. Return the full plan again."]
    issues: list[str] = []

    computed = round(plan.flight_cost_usd + sum(d.est_cost_usd for d in plan.days), 2)
    if abs(computed - plan.total_cost_usd) > max(5.0, 0.02 * computed):
        issues.append(f"total_cost_usd is {plan.total_cost_usd:.0f} but flight + daily costs add up "
                      f"to {computed:.0f}. Fix the arithmetic.")

    budget = float(trip.get("budget_usd") or 0)
    if budget and computed > budget:
        issues.append(f"Plan costs ${computed:,.0f}, over the ${budget:,.0f} budget by "
                      f"${computed - budget:,.0f}. Cut costs (cheaper flight, lodging or activities).")

    start, end = _to_date(trip.get("start_date")), _to_date(trip.get("end_date"))
    if start and end:
        expected = (end - start).days + 1
        if len(plan.days) != expected:
            issues.append(f"Plan has {len(plan.days)} days but the trip is {expected} days "
                          f"({start} to {end}). Provide exactly one entry per day.")
        outside = [d.date for d in plan.days if (dd := _to_date(d.date)) is None or not start <= dd <= end]
        if outside:
            issues.append(f"Days dated outside the trip window {start}..{end}: {', '.join(outside)}.")
    return issues


def render_plan(plan: ItineraryPlan | None, rounds: int, unresolved: list[str]) -> str:
    if plan is None:
        return "Sorry, I couldn't produce a valid itinerary. Please rephrase the trip details."
    lines = [f"**Trip summary:** {plan.summary}", "",
             f"**Flight:** {plan.flight} (${plan.flight_cost_usd:,.0f})", ""]
    for d in plan.days:
        lines.append(f"**Day {d.day} - {d.date}: {d.title}** (~${d.est_cost_usd:,.0f})")
        lines.extend(f"- {a}" for a in d.activities)
        lines.append("")
    lines.append(f"**Estimated total:** ${plan.total_cost_usd:,.0f}")
    if plan.visa_notes:
        lines += ["", "**Entry requirements:**", *[f"- {n}" for n in plan.visa_notes]]
    if plan.assumptions:
        lines += ["", "**Assumptions:**", *[f"- {a}" for a in plan.assumptions]]
    status = (f"Approved by reviewer after {rounds} round(s)." if not unresolved else
              f"Reviewer still flags after {rounds} rounds: " + " ".join(unresolved))
    lines += ["", f"_{status}_"]
    return "\n".join(lines)


class ReviewGate(BaseAgent):
    """Combines code checks with the critic's verdict and decides whether to loop again."""

    max_rounds: int = 3

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        round_no = int(state.get("review_round") or 0) + 1
        plan = _as_model(state.get("draft_plan"), ItineraryPlan)
        critique = _as_model(state.get("critique"), Critique)
        trip = state.get("trip") or {}

        issues = check_plan(plan, trip)
        if critique is not None and not critique.approved:
            issues += critique.issues
        approved = not issues
        done = approved or round_no >= self.max_rounds

        history = list(state.get("review_history") or [])
        history.append({"round": round_no, "approved": approved, "issues": issues})
        delta: dict[str, Any] = {"review_history": history[-10:]}

        if done:
            text = render_plan(plan, round_no, [] if approved else issues)
            # Reset so the next planning request in this session starts fresh.
            delta.update(review_round=0, review_feedback="", final_plan=text)
        else:
            text = f"Review round {round_no}: revision requested.\n" + "\n".join(f"- {i}" for i in issues)
            delta.update(review_round=round_no, review_feedback="\n".join(f"- {i}" for i in issues))

        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            content=types.Content(role="model", parts=[types.Part(text=text)]),
            actions=EventActions(state_delta=delta, escalate=done),
        )


def build_planner(itinerary_model: Any = None, critic_model: Any = None) -> LoopAgent:
    """Models can be injected (e.g. fakes in tests); default is settings.model."""
    itinerary_agent = LlmAgent(
        name="itinerary_agent",
        model=itinerary_model or gemini(),
        description="Drafts a day-by-day itinerary within the trip constraints.",
        instruction=ITINERARY_INSTRUCTION,
        output_schema=ItineraryPlan,
        output_key="draft_plan",
    )
    critic_agent = LlmAgent(
        name="critic_agent",
        model=critic_model or gemini(),
        description="Reviews the draft itinerary against visa rules and feasibility.",
        instruction=CRITIC_INSTRUCTION,
        output_schema=Critique,
        output_key="critique",
        include_contents="none",  # judge only what's in state, not the chat history
    )
    return LoopAgent(
        name="trip_planner",
        description=("Builds a day-by-day itinerary for the saved trip and self-reviews it against "
                     "budget, dates and visa rules. Call after save_trip_details, flight_agent and visa_agent."),
        sub_agents=[itinerary_agent, critic_agent, ReviewGate(name="review_gate", max_rounds=settings.max_review_rounds)],
        max_iterations=settings.max_review_rounds,
    )
