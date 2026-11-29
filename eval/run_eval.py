"""Run the eval set against the live agents and report accuracy, latency, tokens and cost.

Usage:
    python -m eval.run_eval                 # all queries
    python -m eval.run_eval --only visa     # one category (prefix match on id or category)
    python -m eval.run_eval --concurrency 3

Each query runs in a fresh session. A query passes when every check passes:
  - must_include_all / must_include_any / must_not_include  (case-insensitive substrings)
  - expect_tools: the orchestrator called these tools
  - budget_usd: the plan's "Estimated total" is within budget
Results are written to eval/results/<timestamp>.json and eval/results/latest.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

from app.service import TripPilotService

HERE = Path(__file__).parent


def score(case: dict, reply: str, tools: list[str]) -> list[str]:
    """Return a list of failed checks (empty = pass)."""
    text = reply.lower()
    failures = []
    for s in case.get("must_include_all", []):
        if s.lower() not in text:
            failures.append(f"missing '{s}'")
    any_of = case.get("must_include_any", [])
    if any_of and not any(s.lower() in text for s in any_of):
        failures.append(f"missing any of {any_of}")
    for s in case.get("must_not_include", []):
        if s.lower() in text:
            failures.append(f"contains forbidden '{s}'")
    for t in case.get("expect_tools", []):
        if t not in tools:
            failures.append(f"did not call {t}")
    if case.get("expect_tools") == [] and any(t.endswith("_agent") or t == "trip_planner" for t in tools):
        failures.append(f"should not delegate, called {tools}")
    if budget := case.get("budget_usd"):
        m = re.search(r"estimated total:\**\s*\$([\d,]+)", reply, re.IGNORECASE)
        if not m:
            failures.append("no 'Estimated total' in plan")
        elif float(m.group(1).replace(",", "")) > budget:
            failures.append(f"over budget: ${m.group(1)} > ${budget}")
    return failures


async def run_case(service: TripPilotService, case: dict, sem: asyncio.Semaphore) -> dict:
    async with sem:
        try:
            result = await service.chat(case["query"], user_id="eval")
            reply, m = result.reply, result.metrics
            failures = score(case, reply, m.tool_calls)
            row = {"id": case["id"], "category": case["category"], "passed": not failures,
                   "failures": failures, "reply": reply, **m.to_dict()}
        except Exception as exc:  # noqa: BLE001
            row = {"id": case["id"], "category": case["category"], "passed": False,
                   "failures": [f"error: {exc!r}"], "reply": "", "latency_s": 0, "input_tokens": 0,
                   "output_tokens": 0, "est_cost_usd": 0, "tool_calls": [], "review_rounds": 0}
        print(f"{'PASS' if row['passed'] else 'FAIL'}  {row['id']:<12} {row['latency_s']:>6.1f}s  "
              f"{'; '.join(row['failures'])}")
        return row


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["latency_s"]]
    lat = sorted(r["latency_s"] for r in ok) or [0]
    by_cat: dict[str, list[bool]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["passed"])
    plans = [r for r in rows if r["category"] == "plan" and r.get("review_rounds")]
    return {
        "queries": len(rows),
        "accuracy": round(sum(r["passed"] for r in rows) / len(rows), 3),
        "by_category": {c: f"{sum(v)}/{len(v)}" for c, v in by_cat.items()},
        "avg_latency_s": round(statistics.mean(lat), 2),
        "avg_latency_excl_throttle_s": round(statistics.mean(
            [r["latency_s"] - r.get("throttle_wait_s", 0) for r in ok] or [0]), 2),
        "p50_latency_s": round(statistics.median(lat), 2),
        "p95_latency_s": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2),
        "avg_tokens": round(statistics.mean([r["input_tokens"] + r["output_tokens"] for r in ok] or [0])),
        "avg_tokens_per_sec": round(statistics.mean([r.get("tokens_per_sec", 0) for r in ok] or [0]), 1),
        "total_cost_usd": round(sum(r["est_cost_usd"] for r in rows), 4),
        "avg_cost_usd": round(statistics.mean([r["est_cost_usd"] for r in ok] or [0]), 5),
        "avg_review_rounds_per_plan": round(statistics.mean([r["review_rounds"] for r in plans]), 2) if plans else None,
    }


def to_markdown(summary: dict, rows: list[dict]) -> str:
    lines = ["# TripPilot eval results", "", f"_Run: {datetime.now():%Y-%m-%d %H:%M}_", "",
             "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    lines += ["", "| id | result | latency (s) | tokens | cost ($) | failures |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {'pass' if r['passed'] else 'FAIL'} | {r['latency_s']} | "
                     f"{r['input_tokens'] + r['output_tokens']} | {r['est_cost_usd']} | {'; '.join(r['failures'])} |")
    return "\n".join(lines) + "\n"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="run cases whose id or category starts with this")
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()

    cases = [json.loads(line) for line in (HERE / "queries.jsonl").read_text().splitlines() if line.strip()]
    if args.only:
        cases = [c for c in cases if c["id"].startswith(args.only) or c["category"].startswith(args.only)]

    service = TripPilotService()
    sem = asyncio.Semaphore(args.concurrency)
    started = time.perf_counter()
    rows = await asyncio.gather(*(run_case(service, c, sem) for c in cases))
    summary = summarize(rows)
    summary["wall_clock_s"] = round(time.perf_counter() - started, 1)

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"{stamp}.json").write_text(json.dumps({"summary": summary, "results": rows}, indent=2))
    (out / "latest.md").write_text(to_markdown(summary, rows))
    print("\n" + json.dumps(summary, indent=2))
    print(f"\nSaved eval/results/{stamp}.json and eval/results/latest.md")


if __name__ == "__main__":
    asyncio.run(main())
