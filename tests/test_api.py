import dataclasses

from fastapi.testclient import TestClient

from app import main
from app.agents import build_root_agent
from app.service import ChatResult
from app.tracing import RequestMetrics


class FakeService:
    def __init__(self):
        self.calls = []

    async def chat(self, message, user_id="anonymous", session_id=None):
        self.calls.append((message, session_id))
        m = RequestMetrics(session_id=session_id or "new")
        m.add_usage("trip_pilot", 1000, 200)
        m.finish()
        return ChatResult(reply=f"echo: {message}", session_id=session_id or "new", metrics=m,
                          sources=[{"citation": "Japan", "url": ""}], trip={"destination": "Tokyo"})


def test_chat_endpoint(monkeypatch):
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, auto_ingest=False))
    main.app.state.service = FakeService()
    with TestClient(main.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/chat", json={"message": "hi"})
        assert r.status_code == 200
        body = r.json()
        assert body["reply"] == "echo: hi" and body["session_id"] == "new"
        assert body["metrics"]["input_tokens"] == 1000 and body["metrics"]["est_cost_usd"] > 0
        client.post("/chat", json={"message": "again", "session_id": "new"})
        assert main.app.state.service.calls[-1] == ("again", "new")
        assert client.post("/chat", json={"message": ""}).status_code == 422
        assert "TripPilot" in client.get("/").text


def test_root_agent_wiring():
    root = build_root_agent()
    names = {getattr(t, "name", getattr(t, "__name__", "")) for t in root.tools}
    assert names == {"save_trip_details", "flight_agent", "visa_agent", "trip_planner"}


def test_metrics_math():
    m = RequestMetrics()
    m.add_usage("a", 1_000_000, 1_000_000)
    m.latency_s = 2.0
    assert m.cost_usd == round(0.30 + 2.50, 6)
    assert m.tokens_per_sec == 500000.0


async def test_rate_limit_plugin_spaces_calls(monkeypatch):
    from app import tracing

    clock = {"t": 0.0}
    slept = []
    monkeypatch.setattr(tracing.time, "monotonic", lambda: clock["t"])

    async def fake_sleep(s):
        slept.append(s)
        clock["t"] += s

    monkeypatch.setattr(tracing.asyncio, "sleep", fake_sleep)
    plugin = tracing.RateLimitPlugin(rpm=2)
    for _ in range(3):
        await plugin.before_model_callback(callback_context=None, llm_request=None)
    assert len(slept) == 1 and 59 < slept[0] <= 60.1
