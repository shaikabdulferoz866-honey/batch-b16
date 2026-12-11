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

Open the Streamlit dashboard at `http://localhost:8501` and the API docs at `http://localhost:8000/docs`.

For a Postgres/pgvector deployment:

```powershell
docker compose up --build
```

Set `DATABASE_URL=postgresql+psycopg://newspulse:newspulse@localhost:5432/newspulse` in `.env` when running locally against Compose.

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
