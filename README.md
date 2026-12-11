# NewsPulse

A RAG-powered agentic system for personalized, sector-specific news intelligence and semantic search.

NewsPulse ingests news and academic content, tags it by professional sector, stores embeddings for long-term semantic search, scores credibility, verifies important claims against retrieved evidence, and answers natural-language questions with citation-backed responses.

## What is included

- **Sector personalization** — users declare a domain; a profile embedding is built from it.
- **Automated ingestion** — RSS feeds, NewsAPI, and arXiv are pulled and tagged by sector.
- **Semantic archive** — articles are chunked, embedded, and stored for search. SQLite is the default local store; PostgreSQL + pgvector is supported through `DATABASE_URL` and Docker Compose.
- **Credibility scoring** — source reputation plus cross-source corroboration.
- **News Verification Agent** — extracts important claims, retrieves supporting/contradicting evidence, and returns an explainable status.
- **Ask NewsPulse** — RAG question answering with citations, plus an optional plain-LLM comparison.
- **Personalized briefing** — top-ranked sector articles with summaries, credibility, verification status, and feedback controls.
- **Feedback loop** — saves/dismissals refine the profile embedding.
- **Evaluation hooks** — retrieval precision, groundedness, latency, and verification consistency.

## Quick start

```powershell
python -m pip install -r requirements.txt
copy .env.example .env
python scripts/seed.py
python scripts/run_api.py
python scripts/run_ui.py
```

Or start both services together:

```powershell
python scripts/start_all.py
```

Open the Streamlit dashboard at `http://localhost:8501` and the API docs at `http://localhost:8000/docs`.

For a Postgres/pgvector deployment:

```powershell
docker compose up --build
```

Set `DATABASE_URL=postgresql+psycopg://newspulse:newspulse@localhost:5432/newspulse` in `.env` when running locally against Compose.

## Deployment

The API is a standard ASGI app and the UI is a standard Streamlit app, so both can be hosted on common platforms.

**Hugging Face Spaces (Docker SDK)** — recommended all-in-one option:

1. Create a new Space from this repo with SDK = **Docker**.
2. Set Space secrets/env vars: `GEMINI_API_KEYS` (comma-separated), `DATABASE_URL` (optional; defaults to SQLite inside the container), `EMBEDDING_PROVIDER=fastembed`, `ENABLE_SCHEDULER=true`.
3. The included `Dockerfile` serves the API on `$PORT` (Spaces injects `PORT=7860`). Expose the Streamlit UI on a second port or run `streamlit run frontend/app.py --server.port 8501` alongside the API in a custom `entrypoint.sh` if your plan allows multiple ports.

**Streamlit Community Cloud (UI only)** — deploy `frontend/app.py` directly, then set the `NEWS_PULSE_API_URL` secret to your hosted API URL and deploy the API separately (Render, Railway, Fly.io, or a VPS). The Dockerfile works on Render/Fly/Railway as-is since it honors `$PORT`.

**VPS / any Linux host**:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in keys
python scripts/seed.py
uvicorn app.main:app --host 0.0.0.0 --port 8000   # PYTHONPATH=backend
streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0
```

## Configuration

See `.env.example`. Important settings:

- `EMBEDDING_PROVIDER=auto|sentence|fastembed|hash` — `auto` tries Sentence-BERT, then FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX-based), then falls back to a deterministic hash embedder. Set `FASTEMBED_MODEL` to change the FastEmbed model.
- `LLM_PROVIDER` — `auto`, `openai`, `gemini`, or `mock`. `auto` prefers Gemini when `GEMINI_API_KEY`/`GEMINI_API_KEYS` are set.
- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` — OpenAI-compatible LLM settings. Ollama works with `LLM_BASE_URL=http://localhost:11434/v1`.
- `GEMINI_API_KEY`, `GEMINI_API_KEYS`, `GEMINI_MODEL`, `GEMINI_BASE_URL` — Google Gemini settings. `GEMINI_API_KEYS` accepts comma-separated keys for rotation; `AQ.*` auth keys are supported.
- `NEWSAPI_KEY` — enables NewsAPI ingestion.
- `ENABLE_SCHEDULER`, `INGEST_INTERVAL_MINUTES`, `INGEST_ON_STARTUP` — control periodic ingestion.

## API overview

All endpoints are under `/api`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/sectors` | Supported sectors |
| POST | `/profiles` | Create/select a profile |
| GET | `/profiles` | List profiles |
| GET | `/feed?profile_id=...` | Personalized briefing |
| POST | `/ask` | RAG question answering |
| GET | `/articles` | Browse articles |
| GET | `/articles/{id}` | Article detail + verification |
| POST | `/articles/{id}/verify` | Re-run verification |
| POST | `/feedback` | Save/dismiss/helpful feedback |
| POST | `/ingest` | Trigger ingestion |
| POST | `/evaluation/run` | Run evaluation metrics |

## Evaluation

```powershell
python scripts/evaluate.py
```

The evaluator reads `data/eval_queries.json` and reports retrieval precision, groundedness rate, average latency, and verification consistency.

## Project structure

```text
backend/app/
  agents/          Fetch, credibility, verification, answer, briefing agents
  api/             FastAPI routes and schemas
  core/            Config, embeddings, LLM client, text utils, scheduler
  db/              SQLAlchemy models, portable vector type, repository
  ingestion/       RSS/NewsAPI/arXiv fetchers and ingestion pipeline
  rag/             Retriever and grounded answer generator
frontend/app.py    Streamlit dashboard
scripts/           Run API/UI, ingest, seed, evaluate
data/              Seed articles and evaluation queries
```

## Verification status meanings

- `verified` — key claims have sufficient retrieved support.
- `needs_verification` — important claims lack enough independent corroboration.
- `contradicted` — retrieved evidence conflicts with a claim.
- `insufficient_evidence` — not enough evidence was retrieved to decide.

The system provides an explainable verification signal rather than claiming perfect truth detection.
