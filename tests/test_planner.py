"""Tests the self-reflection loop end-to-end with scripted fake LLMs (no API calls)."""

import json
from collections.abc import AsyncGenerator

import pytest
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agents.planner import build_planner, check_plan
from app.agents.schemas import DayPlan, ItineraryPlan

TRIP = {"destination": "Tokyo", "start_date": "2027-04-10", "end_date": "2027-04-12",
        "days": 3, "budget_usd": 2000, "travelers": 1}


def make_plan(day_cost: float, flight: float = 900, days: int = 3) -> ItineraryPlan:
    ds = [DayPlan(day=i + 1, date=f"2027-04-{10 + i}", title=f"Day {i + 1}",
                  activities=["Senso-ji"], est_cost_usd=day_cost) for i in range(days)]
    return ItineraryPlan(summary="Tokyo trip", flight="NorthStar NK123", flight_cost_usd=flight, days=ds,
                         total_cost_usd=flight + day_cost * days, visa_notes=["Visa-free 90 days [1]"])


class ScriptedLlm(BaseLlm):
    """Returns the next scripted text each call and records prompts it saw."""
    model: str = "scripted"
    script: list[str] = []
    seen: list[str] = []

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        self.seen.append(str(llm_request.config.system_instruction))
        text = self.script.pop(0)
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]),
                          usage_metadata=types.GenerateContentResponseUsageMetadata(
                              prompt_token_count=100, candidates_token_count=50))


def test_check_plan_catches_budget_dates_and_math():
    assert check_plan(make_plan(200), TRIP) == []
    over = check_plan(make_plan(500), TRIP)
    assert any("over the $2,000 budget" in i for i in over)
    short = check_plan(make_plan(200, days=2), TRIP)
    assert any("trip is 3 days" in i for i in short)
    bad_math = make_plan(200)
    bad_math.total_cost_usd = 100
    assert any("arithmetic" in i for i in check_plan(bad_math, TRIP))
    assert check_plan(None, TRIP)


@pytest.mark.asyncio
async def test_loop_revises_until_within_budget():
    approve = json.dumps({"approved": True, "issues": []})
    planner_llm = ScriptedLlm(script=[make_plan(500).model_dump_json(), make_plan(200).model_dump_json()], seen=[])
    critic_llm = ScriptedLlm(script=[approve, approve], seen=[])
    runner = Runner(app_name="t", agent=build_planner(planner_llm, critic_llm),
                    session_service=InMemorySessionService(), auto_create_session=True)

    events = [e async for e in runner.run_async(
        user_id="u", session_id="s", state_delta={"trip": TRIP},
        new_message=types.Content(role="user", parts=[types.Part(text="plan it")]))]

    session = await runner.session_service.get_session(app_name="t", user_id="u", session_id="s")
    history = session.state["review_history"]
    assert [h["approved"] for h in history] == [False, True]
    # round 2 prompt contained the gate's feedback (self-reflection)
    assert "over the $2,000 budget" in planner_llm.seen[1]
    final = events[-1].content.parts[0].text
    assert "Approved by reviewer after 2 round(s)" in final
    assert "**Estimated total:** $1,500" in final
    assert session.state["review_round"] == 0 and session.state["review_feedback"] == ""


@pytest.mark.asyncio
async def test_loop_stops_at_max_rounds_and_reports_issues():
    reject = json.dumps({"approved": False, "issues": ["Day 2 is too packed"]})
    plan = make_plan(200).model_dump_json()
    runner = Runner(app_name="t", agent=build_planner(ScriptedLlm(script=[plan] * 3, seen=[]),
                                                       ScriptedLlm(script=[reject] * 3, seen=[])),
                    session_service=InMemorySessionService(), auto_create_session=True)
    events = [e async for e in runner.run_async(
        user_id="u", session_id="s", state_delta={"trip": TRIP},
        new_message=types.Content(role="user", parts=[types.Part(text="plan it")]))]
    final = events[-1].content.parts[0].text
    assert "Reviewer still flags after 3 rounds" in final and "Day 2 is too packed" in final
