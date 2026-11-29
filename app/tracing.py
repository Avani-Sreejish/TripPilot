"""Per-request tracing: latency, token usage, tokens/sec and estimated cost.

An ADK plugin sees every model and tool call, including calls made inside
AgentTool sub-agents (they inherit the runner's plugins). Metrics are collected
into a RequestMetrics object held in a ContextVar for the current request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any

from google.adk.plugins import BasePlugin

from app.config import settings

logger = logging.getLogger("trip_pilot.metrics")

_current: ContextVar["RequestMetrics | None"] = ContextVar("trip_pilot_metrics", default=None)


@dataclass
class AgentUsage:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class RequestMetrics:
    session_id: str = ""
    started: float = field(default_factory=time.perf_counter)
    latency_s: float = 0.0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[str] = field(default_factory=list)
    agents: dict[str, AgentUsage] = field(default_factory=dict)
    review_rounds: int = 0
    throttle_wait_s: float = 0.0  # time spent waiting on the client-side rate limiter

    def add_usage(self, agent: str, input_tokens: int, output_tokens: int) -> None:
        self.llm_calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        usage = self.agents.setdefault(agent, AgentUsage())
        usage.llm_calls += 1
        usage.input_tokens += input_tokens
        usage.output_tokens += output_tokens

    def finish(self) -> "RequestMetrics":
        self.latency_s = round(time.perf_counter() - self.started, 3)
        return self

    @property
    def tokens_per_sec(self) -> float:
        return round(self.output_tokens / self.latency_s, 1) if self.latency_s else 0.0

    @property
    def cost_usd(self) -> float:
        return round(self.input_tokens / 1e6 * settings.price_input_per_m
                     + self.output_tokens / 1e6 * settings.price_output_per_m, 6)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("started")
        data["tokens_per_sec"] = self.tokens_per_sec
        data["est_cost_usd"] = self.cost_usd
        return data


def start_request(session_id: str) -> tuple[RequestMetrics, Any]:
    metrics = RequestMetrics(session_id=session_id)
    return metrics, _current.set(metrics)


def end_request(metrics: RequestMetrics, token: Any) -> RequestMetrics:
    _current.reset(token)
    metrics.finish()
    record = {"event": "request_metrics", **metrics.to_dict()}
    logger.info(json.dumps(record))  # one JSON line -> structured log in Cloud Logging
    try:
        settings.metrics_log.parent.mkdir(parents=True, exist_ok=True)
        with settings.metrics_log.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        pass  # read-only filesystem: stdout logging is enough
    return metrics


class MetricsPlugin(BasePlugin):
    def __init__(self) -> None:
        super().__init__(name="metrics")

    async def after_model_callback(self, *, callback_context, llm_response):
        metrics = _current.get()
        usage = llm_response.usage_metadata
        if metrics is not None and usage is not None and not llm_response.partial:
            output = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
            metrics.add_usage(callback_context.agent_name, usage.prompt_token_count or 0, output)
        return None

    async def after_tool_callback(self, *, tool, tool_args, tool_context, result):
        metrics = _current.get()
        if metrics is not None:
            metrics.tool_calls.append(tool.name)
        return None

    async def after_agent_callback(self, *, agent, callback_context):
        metrics = _current.get()
        if metrics is not None and agent.name == "itinerary_agent":
            metrics.review_rounds += 1
        return None


class RateLimitPlugin(BasePlugin):
    """Spaces out model calls to stay under a requests-per-minute quota (sliding window)."""

    def __init__(self, rpm: int) -> None:
        super().__init__(name="rate_limit")
        self.rpm = rpm
        self._calls: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def before_model_callback(self, *, callback_context, llm_request):
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._calls and now - self._calls[0] >= 60:
                    self._calls.popleft()
                if len(self._calls) < self.rpm:
                    self._calls.append(now)
                    return None
                wait = 60 - (now - self._calls[0]) + 0.05
                if (metrics := _current.get()) is not None:
                    metrics.throttle_wait_s = round(metrics.throttle_wait_s + wait, 2)
                await asyncio.sleep(wait)
