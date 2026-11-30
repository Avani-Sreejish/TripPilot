# TripPilot: Multi-Agent Travel Assistant

A multi-agent travel assistant built with **Google Agent Development Kit (ADK)** and **Gemini**. It uses **RAG** over visa and travel-policy documents, revises its own itineraries through a **critic loop**, and is deployed on **Google Cloud Run**.

Ask it things like *"Do Indian citizens need a visa for Japan?"*, *"Flights from JFK to CDG on May 2"*, or *"Plan 5 days in Tokyo from SFO, $4000, Indian passport, food and temples"*. It routes each request to specialist agents, cites the documents behind every visa fact, and checks the plan against your budget, dates and visa rules before it answers.

### ▶ Demo video

[![Watch the TripPilot demo on YouTube](https://img.youtube.com/vi/Q6pVUZ2AKXA/maxresdefault.jpg)](https://youtu.be/Q6pVUZ2AKXA)

*Click the image to watch the demo on YouTube.*

### Screenshots

![TripPilot welcome page](docs/images/home.jpg)

| A reviewed 5-day plan, with the trip card and cited sources | The trip form, opened from a destination card |
|---|---|
| ![Trip plan for Tokyo](docs/images/chat.jpg) | ![Plan-a-trip form](docs/images/form.jpg) |

The trip plan in the screenshot is a real response from the agents running on `gemini-3.5-flash-lite`.

## Architecture

```mermaid
flowchart LR
    U[User / Web UI] --> API[FastAPI on Cloud Run]
    API --> O[Orchestrator agent<br/>Gemini, ReAct]
    O -->|save_trip_details| S[(Session state<br/>trip constraints)]
    O -->|AgentTool| F[Flight agent] --> FT[search_flights]
    O -->|AgentTool| V[Visa agent] --> R[search_visa_docs] --> C[(ChromaDB<br/>Vertex AI embeddings)]
    O -->|AgentTool| P
    subgraph P[trip_planner: LoopAgent, max 3 rounds]
        I[Itinerary agent<br/>structured plan] --> K[Critic agent<br/>LLM judge] --> G{Review gate<br/>budget, dates, math}
        G -- issues: feedback --> I
    end
    G -- approved --> O
    API -.-> M[[Metrics plugin: latency, tokens,<br/>tokens/sec, cost per request]]
```

| Agent | Type | Job |
|---|---|---|
| `trip_pilot` | `LlmAgent` (root) | Reads the request, saves trip constraints to session state, and calls specialists as tools |
| `flight_agent` | `LlmAgent` + `search_flights` | Finds and compares flights, then recommends one |
| `visa_agent` | `LlmAgent` + `search_visa_docs` | Answers visa and policy questions **only** from retrieved passages, with `[n]` citations |
| `trip_planner` | `LoopAgent` | Runs the self-reflection loop below |
| ↳ `itinerary_agent` | `LlmAgent`, `output_schema=ItineraryPlan` | Drafts a structured day-by-day plan from state (trip, flights, visa findings, reviewer feedback) |
| ↳ `critic_agent` | `LlmAgent`, `output_schema=Critique` | Judges visa compliance, feasibility and fit with the traveler's interests |
| ↳ `review_gate` | custom `BaseAgent` | Runs code checks (budget, day count, date range, cost arithmetic), merges them with the critic's verdict, then exits the loop or sends the feedback back to the planner |

## Features

1. **Hierarchical delegation.** The orchestrator delegates to specialist agents through ADK `AgentTool`. The planner is a `LoopAgent` whose `sub_agents` run in sequence. Every specialist runs a ReAct loop: it reasons, calls a tool, reads the result and answers.
2. **RAG pipeline.** Documents (PDF, Markdown or text) are chunked along paragraph and sentence boundaries with overlap, embedded with Vertex AI `text-embedding-005`, and stored in ChromaDB using cosine distance. At query time the top-k chunks are retrieved, filtered by country, and returned with source citations. Ingest is idempotent because chunk ids are deterministic.
3. **Self-reflection.** The planner writes a *structured* itinerary, so budget and date checks run in code instead of relying on the LLM's arithmetic. The critic LLM covers what code can't judge, such as visa compliance and feasibility. Failed checks go back to the planner as feedback, for up to `MAX_REVIEW_ROUNDS`.
4. **Production bits.**
   - FastAPI with a web UI and a Docker image deployed to Cloud Run.
   - The web UI is a single HTML file. It has a destination photo slideshow, one-click example trips, and a trip form with date pickers so dates are never ambiguous. A trip card and the cited sources appear beside the chat.
   - Session state carries across turns, so a follow-up like *"make it cheaper"* works.
   - An ADK plugin logs latency, input and output tokens, tokens/sec, estimated cost, the tools called and the number of review rounds for every request. It also counts nested sub-agent calls.
   - An eval set of 21 queries with automatic scoring.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # then fill in ONE of the two auth options
```

**Auth:** you need one of these:
- **Gemini API key** (quickest, free tier): create one at [aistudio.google.com/apikey](https://aistudio.google.com/apikey). In `.env`, set `GOOGLE_GENAI_USE_VERTEXAI=FALSE`, `GOOGLE_API_KEY=...`, `TRIPPILOT_EMBEDDING_MODEL=gemini-embedding-001`, `TRIPPILOT_MODEL=gemini-3.5-flash-lite` and `LLM_RPM=14`.
- **Vertex AI** (needed for Cloud Run): run `gcloud auth application-default login`, then set `GOOGLE_CLOUD_PROJECT` in `.env`.

```bash
python ingest.py data/visa_docs/                       # build the vector store
python ingest.py --query "Indian visa for Japan" --country japan   # sanity-check retrieval
uvicorn app.main:app --reload                           # open http://localhost:8000
```

Open http://localhost:8000/?debug to also see each answer's latency, token count, estimated cost and review rounds.

API:
```bash
curl -s localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message": "Do US citizens need an ETA for the UK?"}' | python -m json.tool
# pass the returned session_id back to continue the conversation
```

You can also debug the agents in ADK's web UI with `adk web`: it loads `trip_pilot_adk/agent.py`, so run it from the repo root.

## Tests and evaluation

```bash
pytest -q                     # offline: no API calls (fake embeddings + scripted fake LLMs)
python -m eval.run_eval       # live: runs eval/queries.jsonl against Gemini
python -m eval.run_eval --only visa
```

The unit tests cover chunking, ingestion and retrieval, the tools, and the API. They also run the **reflection loop end to end** with scripted LLMs: the first draft goes over budget, the gate's feedback appears in the planner's next prompt, and the second draft is approved.

The eval scores each answer on required and forbidden phrases, whether the right agent was called, and whether the plan stays within budget. It writes `eval/results/latest.md`.

### Results

Live run on 2026-11-30: `gemini-3.5-flash-lite` on a free-tier Gemini API key, 21 queries, run one at a time (`eval/results/latest.md`).

| Metric | Value |
|---|---|
| Accuracy | **21/21 (100%)**: visa 11/11, unknown-country refusal 1/1, policy 2/2, flights 3/3, plans 3/3, off-topic 1/1 |
| Avg latency, visa / flight question | **~3.9 s** (4 LLM calls) |
| Avg latency, full trip plan | **~12.5 s** (~11 LLM calls across 5 agents) |
| Avg tokens / request | ~5,900 |
| Plans within budget | 3/3 (approved by the reviewer on the first round) |

Latencies exclude time spent waiting on the free tier's 15 requests/min limit (`LLM_RPM=14`). The raw numbers, including that wait, are in the results file. The accuracy checks are keyword-based (required and forbidden phrases, which agent was called, budget), so they are a sanity check, not a full quality score. Cost per request depends on your model's price: set `PRICE_INPUT_PER_M` / `PRICE_OUTPUT_PER_M` (USD per 1M tokens) to get accurate cost estimates.

**Free-tier notes:** full Flash models were very slow on a new free key (2–5 min per call), while Flash-Lite answered in about 1 s. For local runs, set `TRIPPILOT_MODEL=gemini-3.5-flash-lite` and `LLM_RPM=14` in `.env`. Every model call also retries automatically on 429/5xx errors.

## Deploy to Cloud Run

```bash
gcloud auth login
./deploy.sh your-gcp-project-id us-central1
```

This enables the required APIs, grants the runtime service account `roles/aiplatform.user`, and builds and deploys the container. On first start the app ingests `data/visa_docs` into a local ChromaDB, because `AUTO_INGEST=true`.

The service is deployed **publicly** (`--allow-unauthenticated`) with `max-instances=2` so you can demo it. Drop that flag when you're not demoing, because every request costs Gemini tokens.

## Project structure

```
app/
  main.py              FastAPI app + startup ingest
  service.py           ADK Runner, sessions, per-request metrics
  tracing.py           Metrics plugin (tokens, latency, cost)
  config.py            All settings (env-overridable)
  agents/
    orchestrator.py    root agent + routing instructions
    specialists.py     flight_agent, visa_agent
    planner.py         LoopAgent: itinerary -> critic -> review gate
    schemas.py         ItineraryPlan / Critique (structured outputs)
  tools/               search_flights (mock), search_visa_docs (RAG), save_trip_details (state)
  rag/                 loader -> chunking -> embeddings -> ChromaDB store
  static/index.html    web UI (chat, trip form, trip card, sources)
data/visa_docs/        knowledge base (replace with official PDFs)
eval/                  queries.jsonl + run_eval.py
tests/                 offline unit + integration tests
```

## Design decisions

- **Agents as tools rather than transfers.** With `sub_agents` transfer, control passes to the sub-agent and the orchestrator can't combine several specialists in one turn. `AgentTool` lets the orchestrator call the flight agent, then the visa agent, then the planner, and write one answer. Results move through session state (`output_key`), so the planner reads `{flight_options}` and `{visa_findings}` without passing text around.
- **Hybrid critic.** LLMs are unreliable at adding up 7 daily costs. A structured output plus a check in code catches over-budget plans every time, and the LLM critic is left with the judgment calls.
- **Grounded visa answers.** The visa agent may only use retrieved passages and must say when the documents don't cover a question. This is tested by `visa-12` in the eval.
- **Mock flight provider.** It is deterministic (seeded by route and date, priced by great-circle distance), so evals are reproducible and the project runs for free. To use a real API, replace `search_flights`.

## Knowledge base note

The files in `data/visa_docs/` are **short demo summaries** with links to the official sources, last reviewed in Nov 2026. The travel policy is fictional. Visa rules change often, so before relying on any answer, add official PDFs from embassy or government sites to `data/visa_docs/`. Name them like `japan_*.pdf` so the country filter works. Then re-run `python ingest.py data/visa_docs/ --reset`.

## Tech stack
Python · Google ADK · Gemini (Vertex AI) · Vertex AI Embeddings · ChromaDB · FastAPI · Docker · Google Cloud Run · GitHub Actions

## License

[MIT](LICENSE). Destination photos in the web UI are loaded from [Unsplash](https://unsplash.com) under the Unsplash License.
