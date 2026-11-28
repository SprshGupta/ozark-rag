# IntelliRAG

**A multi-tenant, multi-agent Retrieval-Augmented Generation (RAG) API: ingest documents, web pages and media into per-agent vector collections, then answer questions over them with an LLM.**

![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.123-009688?logo=fastapi&logoColor=white)
![Celery](https://img.shields.io/badge/Celery-5.6-37814A?logo=celery&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.3-FF6F00)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)

---

## Table of Contents

1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Tech Stack](#tech-stack)
4. [Architecture](#architecture)
5. [Directory Structure](#directory-structure)
6. [File Reference](#file-reference)
7. [Getting Started](#getting-started)
8. [How to Run](#how-to-run)
9. [Usage / API Reference](#usage--api-reference)
10. [Configuration](#configuration)
11. [Deployment](#deployment)
12. [Troubleshooting / Notes](#troubleshooting--notes)

---

## Overview

IntelliRAG is a backend service for building "chat with your documents" agents. It is aimed at teams that need to host several knowledge-base assistants for several organisations (tenants) from one deployment.

The data model is a hierarchy:

```
Tenant ──▶ Agent ──▶ Data sources (files, URLs, media)
                └──▶ Deployments (public/private slugs, Slack/Teams bots)
```

Each **agent** owns its own vector-store collection, LLM/embedding provider, system prompt and starter questions. Content is pushed through an asynchronous ingestion pipeline (extract → chunk → embed → index) run by Celery, and queried through `/api/search`, which retrieves, re-ranks and generates a grounded answer with sources and follow-up questions.

The same agents can be exposed through a REST API, a streaming endpoint, a Model Context Protocol (MCP) endpoint, a Slack bot and a Microsoft Teams bot.

---

## Key Features

- **Multi-tenant, multi-agent** – tenants, users, agents, deployments, feedback and metrics stored in SQLite (`app/utils/db/`).
- **JWT authentication** – register / login / OAuth2 password-flow token endpoint; most routers are protected via `Depends(get_current_user)`.
- **Asynchronous ingestion** – `POST /api/data/ingest` uploads a file to S3 (if supplied) and dispatches a Celery task; per-stage status (`data_extraction`, `chunking`, `embedding`, `vector_store`) is tracked and can be polled or cancelled.
- **Broad extraction support** – PDF (PyPDF2 / pdfplumber / PyMuPDF, optional LandingAI ADE), DOCX, PPTX, XLS/XLSX, CSV, TXT, images (OCR via Tesseract + vision LLM), web pages (Playwright + html2text), audio and video (Whisper transcription).
- **Bulk web ingestion** – URL discovery (`POST /api/data/fetch-urls`) and `POST /api/data/bulk-ingest-urls`.
- **Chunking strategies** – fixed-size, recursive (LangChain text splitters) and semantic.
- **Pluggable embeddings** – OpenAI (default), local BGE (`sentence-transformers`) or an OpenAI-compatible proxy ("UniStack").
- **Search pipeline** – vector retrieval from ChromaDB, LLM re-rank + diversification, LLM answer generation with summary and follow-up questions; non-streaming, streaming (`/search/stream`) and retrieval-only (`/search/rag`) modes.
- **LLM routing** – optional per-request routing between low / medium / high model tiers (`LLMConfig.LLMRouting`).
- **Multiple LLM providers** – OpenAI, a self-hosted Llama endpoint (OpenAI-compatible), or the UniStack proxy.
- **Deployments** – publish an agent under a slug; public deployments without `require_auth` can be queried through `/api/search/stream` without a JWT.
- **Integrations** – Slack Events API bot (signature-verified), Microsoft Teams bot (Bot Framework), and an MCP server mounted at `/mcp`.
- **Cost metrics** – token counting and cost aggregation per agent / tenant (`app/services/metrics/`).

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 (Docker image) / 3.13 (noted in `requirements.txt`) |
| Web framework | FastAPI 0.123, Uvicorn 0.38 (dev), Gunicorn 23 + `UvicornWorker` (Docker) |
| Background jobs | Celery 5.6 with Redis 7 broker/result backend |
| Relational store | SQLite via `aiosqlite` |
| Vector store | ChromaDB 1.3 (embedded, persisted on disk) |
| Object storage | AWS S3 via `boto3` |
| LLMs | OpenAI SDK 2.x, LangChain OpenAI, self-hosted Llama (OpenAI-compatible HTTP), UniStack proxy |
| Embeddings | OpenAI embeddings, `sentence-transformers` (BGE), UniStack |
| Extraction | PyPDF2, pdfplumber, PyMuPDF, LandingAI ADE, python-docx, openpyxl, xlrd, pandas, pytesseract, OpenCV, Pillow, Playwright, BeautifulSoup, html2text, Whisper (optional) |
| Auth | PyJWT, `pwdlib[argon2]` password hashing |
| Integrations | `slack_sdk`, `botbuilder-core` (Teams), `mcp` 1.26 |
| Packaging | Docker multi-stage build, docker-compose |

---

## Architecture

```mermaid
flowchart LR
    C[Client / UI] -->|JWT| API[FastAPI app<br/>app/main.py]
    S[Slack] -->|/api/slack/events| API
    T[Teams] -->|/api/messages| API
    M[MCP client] -->|/mcp| API

    subgraph Ingestion
        API -->|POST /api/data/ingest| S3[(AWS S3)]
        API -->|task.delay| R[(Redis)]
        R --> W[Celery worker<br/>in-process thread]
        W --> X[Extract<br/>PDF/DOCX/Web/Audio/Video]
        X --> CH[Chunk<br/>fixed / recursive / semantic]
        CH --> E[Embed<br/>OpenAI / BGE / UniStack]
        E --> V[(ChromaDB)]
    end

    subgraph Search
        API -->|POST /api/search| RT[Retrieve top-k]
        RT --> V
        RT --> RR[LLM re-rank]
        RR --> G[LLM answer<br/>OpenAI / Llama / UniStack]
    end

    API <--> DB[(SQLite<br/>tenants, agents, ingestions, metrics)]
```

**How it works**

1. **Startup** (`lifespan` in `app/main.py`) – creates the LLM client, embedding client and vector store, initialises the ingestion and search services on `app.state`, creates SQLite tables, warms the credentials cache, starts a Celery worker in a background thread, and starts the MCP session manager.
2. **Ingestion** – `POST /api/data/ingest` accepts a multipart form with a JSON `ingest_request` and an optional `file`. Files are uploaded to S3 and the S3 URL becomes the source. A Celery task (`app/utils/tasks/ingestion_task.py`) runs extraction → chunking → embedding → vector indexing and updates stage status in SQLite. Starter questions for the agent are regenerated afterwards.
3. **Search** – `POST /api/search` loads agent/tenant config, retrieves candidates from the agent's Chroma collection, re-ranks them with an LLM, and generates the final answer plus follow-up questions. Searches and costs are recorded for metrics.

---

## Directory Structure

```text
ozark-rag/
├── .dockerignore                 # Excludes docs, secrets, venvs, app/db/ and examples/ from the image
├── .env.example                  # Template for required/optional environment variables
├── .gitignore                    # Git ignore rules (secrets, venvs, local DB/Chroma data, logs)
├── CLAUDE.md                     # Notes for AI coding assistants (architecture summary)
├── Dockerfile                    # Multi-stage image: deps + Chromium builder, slim gunicorn runtime
├── README.md                     # This file
├── VERSION                       # Image version string (0.0.16); not read by code
├── VERSIONINDIGO                 # Separate version string (0.0.2) for another deployment target; not read by code
├── docker-compose.yml            # Redis + API service with persisted SQLite/Chroma volume
├── requirements.txt              # Pinned Python dependencies
├── examples/
│   ├── audio_rag_example.py      # Standalone demo of audio transcription + ingestion (see Notes)
│   └── video_rag_example.py      # Standalone demo of video transcription + ingestion (see Notes)
└── app/
    ├── main.py                   # ▶ FastAPI entry point: lifespan init, router registration, /mcp mount
    ├── config/
    │   └── config.py             # All settings read from env (DB, JWT, LLM/embedding providers, Celery, S3, Teams)
    ├── constants/
    │   └── constants.py          # Shared constants (e.g. token URL)
    ├── routers/                  # HTTP layer – one module per resource (all mounted under /api)
    │   ├── auth.py               # /auth – register, login, token, logout, me; JWT dependency
    │   ├── user.py               # /user – user CRUD
    │   ├── tenant.py             # /tenant – tenant CRUD (DB/storage/ingestion/search config)
    │   ├── agent.py              # /agent – agent CRUD, config, document count
    │   ├── upload.py             # /data/upload – upload metadata (in-memory stub, see Notes)
    │   ├── ingest.py             # /data/ingest, /data/cleanup, /data/bulk-ingest-urls – ingestion lifecycle
    │   ├── fetch_urls.py         # /data/fetch-urls – discover URLs on a site for bulk ingestion
    │   ├── search.py             # /search – answer, stream, rag-only, history, presigned URLs
    │   ├── deployment.py         # /deployment – publish agents under slugs
    │   ├── feedback.py           # /feedback – answer feedback
    │   ├── metrics.py            # /metrics – cost metrics per agent/tenant
    │   ├── mcp.py                # /mcp/tools, /mcp/chat – REST wrappers around the MCP server
    │   ├── slack.py              # /slack/events, /slack/actions – Slack bot webhooks
    │   ├── teams.py              # /messages + internal ingest/search – Microsoft Teams bot
    │   ├── health.py             # /health – liveness probe
    │   ├── credentials.py        # /api-keys – per-tenant provider keys (router DISABLED in main.py)
    │   └── download.py           # /download/db – SQLite download (router DISABLED in main.py)
    ├── schemas/                  # Pydantic request/response models for each router
    ├── services/
    │   ├── agent/                # Agent helpers, starter-question generation
    │   ├── ingestion/
    │   │   ├── data_extraction/  # Extractors: document/ (pdf, doc, pptx, xls, csv, txt, image, web) and media/ (audio, video)
    │   │   ├── chunking/         # Fixed-size, recursive and semantic chunkers
    │   │   ├── embedding/        # OpenAI, BGE, UniStack (+ Groq/Snowflake variants)
    │   │   ├── vector_store/     # ChromaDB implementation; Pinecone/Couchbase stubs
    │   │   └── fetch_url/        # Site URL discovery
    │   ├── search/
    │   │   ├── retriever/        # Vector-store retriever
    │   │   ├── re_rank/          # LLM re-ranker + diversification
    │   │   ├── response_generator/ # LLM answer generation (blocking + streaming)
    │   │   ├── query_normalizer/ # Query rewriting interface (stub)
    │   │   └── post_processer/   # Response post-processing interface (stub)
    │   ├── llm/                  # LLM client factory, OpenAI/Llama/UniStack clients, prompts, tool schemas
    │   ├── mcp/                  # FastMCP server, tool registration, MCP chat client
    │   ├── metrics/              # Token counter and cost calculator
    │   ├── slack.py              # Slack bot logic (calls back into the search API)
    │   └── teams.py              # Teams bot logic (Bot Framework activity handling)
    └── utils/
        ├── db/                   # aiosqlite connection, table creation and per-table CRUD
        ├── tasks/
        │   ├── celery.py         # Celery app + in-process worker thread start/stop
        │   └── ingestion_task.py # Celery task running the ingestion pipeline
        ├── storage/storage.py    # S3 upload/download/delete/presign helpers
        ├── inits/inits.py        # Builds ingestion & search services on app.state
        ├── crypto.py             # RSA helpers used to decrypt stored provider keys
        ├── base_utils.py         # Provider/API-key resolution helpers
        ├── ingestion_utils.py    # Ingestion helper functions
        ├── prompt_utils.py       # Prompt assembly helpers
        ├── logger_utils.py       # Shared logger / log file
        └── state/app_state_utils.py # Accessors for objects stored on app.state
```

Folder-level design notes live in `readme.md` files under `app/services/` (ingestion, chunking, embedding, vector_store, search and its sub-stages). `cost-calculator/`, `latency-calculator/`, `recommendation-engine/` and `upload/` contain only those notes, no code.

---

## File Reference

| File | Purpose | How / when to run it |
|---|---|---|
| ▶ `app/main.py` | FastAPI application and startup lifecycle | `cd app && uvicorn main:app --port 8000 --reload` (dev) or `cd app && python main.py` |
| ▶ `docker-compose.yml` | Runs Redis + the API container | `docker compose up -d --build` from the repo root |
| ▶ `Dockerfile` | Production image (gunicorn + UvicornWorker on :8000) | `docker build -t intellirag-api .` |
| `app/utils/tasks/celery.py` | Celery app; worker is started automatically in a thread by `main.py` | No separate command needed; Redis must be reachable at `CELERY_BROKER_URL` |
| `app/utils/tasks/ingestion_task.py` | The ingestion Celery task | Triggered by `POST /api/data/ingest` |
| `app/config/config.py` | Central configuration from environment variables | Edit `.env`, not this file, for normal changes |
| `.env.example` | Environment template | `cp .env.example .env` |
| `requirements.txt` | Python dependencies | `pip install -r requirements.txt` |
| `examples/audio_rag_example.py` | Audio RAG demo | `python examples/audio_rag_example.py` (imports may be outdated, see Notes) |
| `examples/video_rag_example.py` | Video RAG demo | `python examples/video_rag_example.py` (imports may be outdated, see Notes) |
| `VERSION`, `VERSIONINDIGO` | Release/image tags kept by hand | Not used by code or Dockerfile |

---

## Getting Started

### Prerequisites

| Requirement | Version / notes |
|---|---|
| Python | 3.12+ (Docker uses `python:3.12-slim`; `requirements.txt` header says 3.13) |
| Redis | 7.x – Celery broker and result backend |
| Tesseract OCR | Needed for image OCR (`pytesseract`) |
| FFmpeg | Needed for audio/video extraction |
| Playwright Chromium | Needed for web scraping (`playwright install chromium`) |
| AWS S3 bucket + credentials | Needed to ingest uploaded files (files are stored in S3 before processing) |
| OpenAI API key | Default LLM and embedding provider |
| Docker + Docker Compose | Optional, for the containerised setup |

### Clone and install

```bash
git clone https://github.com/SprshGupta/ozark-rag.git
cd ozark-rag

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
```

Optional extras that are imported lazily and are **not** in `requirements.txt`:

```bash
pip install openai-whisper librosa   # local Whisper transcription for audio/video
```

### Environment setup

```bash
cp .env.example .env
# then edit .env
```

| Variable | Required | Description |
|---|---|---|
| `PORT` | no (8000) | Port used by `python main.py` |
| `ALLOW_ORIGINS` | yes | JSON array of allowed CORS origins, e.g. `["http://localhost:3000"]` |
| `PYTHON_PATH` | yes | Absolute path to the repo root (added to `sys.path` so `app.*` imports resolve) |
| `SQLite_DB_PATH` | yes | Path of the SQLite database file (no default) |
| `CHROMA_STORAGE_PATH` | no (`app/db/chroma`) | ChromaDB persistence directory |
| `JWT_SECRET_KEY` | yes | Secret used to sign JWTs |
| `JWT_ALGORITHM` | no (`HS256`) | JWT signing algorithm |
| `JWT_ACCESS_TOKEN_EXPIRE_DAYS` | no (30) | Token lifetime in days |
| `OPENAI_API_KEY` | yes (default provider) | OpenAI key for LLM, embeddings, re-ranking and vision |
| `CELERY_BROKER_URL` | no (`redis://localhost:6379/0`) | Redis URL for Celery broker and results |
| `CELERY_WORKER_POOL` / `CELERY_TASK_QUEUE` | no | Celery pool (`solo`) and queue name |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | for file ingestion | S3 credentials |
| `AWS_REGION` | no (`ap-south-1`) | S3 region |
| `AWS_S3_BUCKET` | for file ingestion | S3 bucket for uploaded documents and media |
| `DOCUMENTS_PATH` / `MEDIA_PATH` | no | S3 key prefixes for documents and media |
| `UNISTACK_PROXY_BASE_URL` / `UNISTACK_PROXY_API_KEY` | only for UniStack | OpenAI-compatible proxy endpoint and key |
| `UNISTACK_DEFAULT_LLM_MODEL` / `UNISTACK_DEFAULT_EMBEDDING_MODEL` | no | Default proxy model names |
| `UNISTACK_COST_URL` | no | Monitor endpoint used by `/api/metrics` when `provider="unistack"` |
| `LLAMA_BASE_URL` / `LLAMA_MODEL` / `LLAMA_API_KEY` / `LLAMA_TIMEOUT_S` | only for self-hosted Llama | Llama chat-completions endpoint settings |
| `OPENAI_MODEL` | no | Model used by the MCP chat client |
| `VISION_LLM_PROVIDER` | no (`openai`) | `openai` or `unistack` for image description |
| `VISION_AGENT_API_KEY` | optional | LandingAI ADE key for advanced PDF parsing |
| `PROCESS_IMAGES` / `IMAGE_MIN_SIZE` / `MAX_PARALLEL_WORKERS` | no | Image extraction toggles and parallelism |
| `CHROMA_MAX_BATCH_SIZE` | no | Max batch size for Chroma upserts |
| `RSA_PRIVATE_KEY` / `RSA_PUBLIC_KEY` | optional | PEM keys used to decrypt/encrypt stored provider API keys |
| `MCP_DNS_REBINDING_PROTECTION` / `MCP_ALLOWED_HOSTS` / `MCP_ALLOWED_ORIGINS` | no | MCP transport security |
| `SLACK_SIGNING_SECRET` / `SLACK_BOT_TOKEN` | only for Slack bot | Slack app credentials |
| `SLACK_BOT_TENANT_ID` / `SLACK_BOT_AGENT_ID` / `SLACK_BOT_DEPLOYMENT_SLUG` | only for Slack bot | Which agent the Slack bot answers with |
| `BOT_APP_ID` / `BOT_APP_PASSWORD` / `TENANT_ID` | only for Teams bot | Bot Framework app credentials |
| `TEAMS_APP_ID` / `TEAMS_APP_PASSWORD` (or `MICROSOFT_APP_ID` / `MICROSOFT_APP_PASSWORD`) | only for Teams bot | Alternate names read by `TeamsConfig` |
| `BOT_TENANT_ID` / `BOT_AGENT_ID` / `BOT_DEPLOYMENT_SLUG` / `BOT_SYSTEM_PROMPT` | only for Teams bot | Which agent the Teams bot answers with |
| `PUBLIC_URL` / `API_BASE_URL` | only for bots | Public base URL of this service, used by the bots |

### Models / weights

No weights are stored in the repo. OpenAI is the default for both LLM and embeddings. To use local BGE embeddings in Docker, bake the model into the image at build time:

```bash
docker build --build-arg PRELOAD_EMBED_MODEL=BAAI/bge-large-en-v1.5 -t intellirag-api .
```

---

## How to Run

### Local development (API + in-process Celery worker)

```bash
# 1. Start Redis
redis-server            # or: docker run -d -p 6379:6379 redis:7-alpine

# 2. Run the API from the app/ directory (imports are cwd-relative)
cd app
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
# alternative: python main.py   (uses $PORT)
```

`main.py` starts a Celery worker in a daemon thread on startup, so no separate `celery worker` command is required. Interactive docs: <http://localhost:8000/api/docs> (ReDoc at `/api/redoc`).

### Docker Compose

```bash
cp .env.example .env    # fill in secrets
docker compose up -d --build
docker compose logs -f api
docker compose down
```

Compose overrides `CELERY_BROKER_URL`, `SQLite_DB_PATH`, `CHROMA_STORAGE_PATH` and `PYTHON_PATH` for the container and persists `/intellirag/app/db` in the `intellirag_db` volume. Redis is only reachable on the internal network.

### Docker only

```bash
docker build -t intellirag-api .
docker run --env-file .env -p 8000:8000 -e WEB_CONCURRENCY=2 intellirag-api
```

### Tests / lint

There is no test suite, linter config or Makefile in this repository.

---

## Usage / API Reference

All routes are prefixed with `/api`. "Auth" = requires `Authorization: Bearer <token>`.

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/health` | – | Liveness check, returns `{"status":"ok"}` |
| POST | `/api/auth/register` | – | Create a user |
| POST | `/api/auth/login` | – | Email/password login → JWT |
| POST | `/api/auth/token` | – | OAuth2 password-form token (used by Swagger "Authorize") |
| POST | `/api/auth/logout` | yes | Logout |
| GET | `/api/auth/me` | yes | Current user |
| POST/GET/PUT/DELETE | `/api/user/create`, `/list`, `/list/{id}`, `/update/{id}`, `/delete/{id}` | yes | User CRUD |
| POST/GET/PUT/DELETE | `/api/tenant/create`, `/list`, `/list/{id}`, `/update/{id}`, `/delete/{id}` | yes | Tenant CRUD |
| POST/GET/PUT/DELETE | `/api/agent/create`, `/list`, `/list/{id}`, `/update/{id}`, `/delete/{id}` | yes | Agent CRUD |
| GET | `/api/agent/config/{agent_id}` | yes | Resolved agent configuration |
| POST | `/api/data/upload` | yes | Register an upload (metadata only, see Notes) |
| POST | `/api/data/ingest` | yes | Start ingestion (multipart: `ingest_request` JSON + optional `file`) |
| GET | `/api/data/ingest` / `/api/data/ingest/{ingest_id}` | yes | List / get ingestion status |
| GET | `/api/data/ingest/task/{task_id}` | yes | Celery task status |
| PUT | `/api/data/ingest/{ingest_id}/cancel` | yes | Cancel ingestion |
| DELETE | `/api/data/ingest/{ingest_id}` | yes | Delete ingestion, its vectors and S3 objects |
| POST | `/api/data/cleanup` | yes | Clean up data for an agent |
| POST | `/api/data/fetch-urls` | yes | Discover URLs under a site |
| POST | `/api/data/bulk-ingest-urls` | yes | Queue many URLs for ingestion |
| POST | `/api/search` | yes | Retrieve + re-rank + LLM answer |
| POST | `/api/search/stream` | conditional | Streaming answer; no JWT needed for a public deployment slug without `require_auth` |
| POST | `/api/search/rag` | yes | Retrieval + re-rank only, no generation |
| GET | `/api/search` / `/api/search/{search_id}` | yes | Search history / single result |
| GET | `/api/search/get-presigned-url` | yes | Presigned S3 URL for a cited source |
| POST/GET/PUT/DELETE | `/api/deployment/create`, `/list`, `/list/{id}`, `/slug/{slug}`, `/update/{id}`, `/delete/{id}` | mostly | Agent deployments |
| POST/GET | `/api/feedback/create`, `/list`, `/list/{id}` | yes | Feedback |
| POST | `/api/metrics/` | yes | Cost metrics for an agent or tenant |
| GET | `/api/mcp/tools` | – | List MCP tools |
| POST | `/api/mcp/chat` | – | Natural-language query routed to MCP tools |
| POST | `/api/slack/events`, `/api/slack/actions` | Slack signature | Slack webhooks |
| POST | `/api/messages` | Bot Framework | Teams bot messages |
| * | `/mcp` | – | MCP streamable-HTTP endpoint |

### Example: register, log in, create a tenant and agent

```bash
BASE=http://localhost:8000/api

curl -s -X POST $BASE/auth/register -H 'Content-Type: application/json' \
  -d '{"name":"Admin","email":"admin@example.com","mobile":"0000000000","password":"change-me","role":"admin"}'

TOKEN=$(curl -s -X POST $BASE/auth/login -H 'Content-Type: application/json' \
  -d '{"email":"admin@example.com","password":"change-me"}' | jq -r .access_token)

curl -s -X POST $BASE/tenant/create -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"name":"Acme","email":"ops@example.com"}'

curl -s -X POST $BASE/agent/create -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"tenant_id":"<tenant_id>","name":"Support bot"}'
```

### Example: ingest a PDF

```bash
curl -s -X POST $BASE/data/ingest -H "Authorization: Bearer $TOKEN" \
  -F 'ingest_request={"source":{"agent_id":"<agent_id>"},"agent_id":"<agent_id>","tenant_id":"<tenant_id>"}' \
  -F 'file=@./handbook.pdf'
# → {"ingest_id": "...", "source": {...}, "message": "...", "tenant_id": "...", "agent_id": "...", ...}

curl -s $BASE/data/ingest/<ingest_id> -H "Authorization: Bearer $TOKEN"
# → stages.data_extraction / chunking / embedding / vector_store with status and timestamps
```

### Example: ask a question

```bash
curl -s -X POST $BASE/search -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"query":"What is the leave policy?","agent_id":"<agent_id>","tenant_id":"<tenant_id>","top_k":5}'
```

Response shape (`SearchResponse`):

```json
{
  "search_id": "uuid",
  "query": "What is the leave policy?",
  "agent_id": "…",
  "tenant_id": "…",
  "results": [{"document_id": "…", "document_text": "…", "score": 0.82, "metadata": {}}],
  "answer": "…",
  "follow_up_questions": ["…"],
  "total_results": 5,
  "search_time_ms": 1234.5,
  "created_at": "2025-01-01T00:00:00Z"
}
```

Optional `SearchRequest` fields: `filters`, `chat_history`, `deployment_slug`, `llm_provider`, `embedding_provider`, `llm_routing`, `system_prompt`, `summary_prompt` (bool), `followup_questions` (bool).

---

## Configuration

| Where | What |
|---|---|
| `.env` | All runtime settings (see the table above) – loaded by `python-dotenv` at import of `app/main.py` |
| `app/config/config.py` | Defaults and provider enums: `LLMConfig` (providers, default models, routing tiers), `EmbeddingConfig` (`openai`, `bge`, `unistack`), `VisionLLMConfig`, `StarterQuestionsConfig`, `CeleryConfig` (30 min hard / 25 min soft task limits), `MCPConfig`, `StorageConfig` |
| Tenant record | `db_config`, `storage_config`, `ingestion_config`, `search_config` JSON – defaults for every agent in the tenant |
| Agent record | `vector_db`, `llm_provider`, `embedding_provider`, `prompts.system_prompt`, `llm_routing`, `starter_questions` – override tenant defaults |
| `Dockerfile` env | `WEB_CONCURRENCY` (gunicorn workers, default 2), `LOG_LEVEL`, `PRELOAD_EMBED_MODEL` build arg |

---

## Deployment

- **Image**: `Dockerfile` is a two-stage build. Stage 1 compiles dependencies into `/opt/venv`, installs Playwright Chromium and optionally pre-downloads an embedding model. Stage 2 is `python:3.12-slim` with Tesseract, FFmpeg and Chromium system libraries, running as non-root `appuser` (uid 1001).
- **Process model**: `gunicorn main:app -k uvicorn.workers.UvicornWorker` on port 8000, 120 s timeout, worker recycling after ~1000 requests.
- **Health check**: `curl -f http://localhost:8000/api/health` (Dockerfile and compose).
- **Persistence**: mount a volume at `/intellirag/app/db` for SQLite and ChromaDB data.
- **Compose**: `docker-compose.yml` runs `redis:7-alpine` (read-only, internal network only) and the API with `no-new-privileges`.
- No Kubernetes manifests or CI pipelines are included in this repository.

---

## Troubleshooting / Notes

- **Run from `app/`** – `main.py` imports both `config.config` (relative to `app/`) and `app.services…` (relative to the repo root via `PYTHON_PATH`). Running `uvicorn app.main:app` from the root, or leaving `PYTHON_PATH` unset, causes `ModuleNotFoundError`.
- **`SQLite_DB_PATH` has no default** – if unset, database initialisation fails (logged as a warning at startup) and every DB call errors.
- **`ALLOW_ORIGINS` must be valid JSON** (`json.loads` at import time); a bare URL crashes startup.
- **Redis must be up before startup** – the in-process Celery worker and `task.delay()` need the broker; ingestion returns HTTP 500 "Failed to dispatch ingestion task" otherwise.
- **File ingestion requires S3** – uploaded files are always pushed to S3 first (`app/utils/storage/storage.py` only implements AWS).
- **Only ChromaDB is implemented** – `pinecone_db.py` and `couchbase_db.py` are stubs; the tenant schema lists many other engines that have no implementation.
- **Stubbed stages** – `query_normalizer/` and `post_processer/` are interfaces only; the search route uses the raw query. `POST /api/data/upload` stores metadata in an in-memory dict and does not persist the file – use `/api/data/ingest` with a `file` instead.
- **Disabled routers** – `/api/api-keys` and `/api/download/db` are commented out in `main.py` for security reasons (no ownership/role checks).
- **Unauthenticated internal endpoints** – `/api/data/ingest/internal`, `/api/search/internal` and `/api/data/files/{filename}` (Teams bot helpers) and `/api/mcp/*` have no JWT check. Restrict them at the network/gateway level in production.
- **Hard-coded fallback hosts** – `config.py` and `llama_client.py` contain default IP/hostnames for the UniStack proxy, its cost monitor and the Llama endpoint; always set `UNISTACK_PROXY_BASE_URL`, `UNISTACK_COST_URL` and `LLAMA_BASE_URL` explicitly.
- **Examples may be stale** – `examples/*.py` import `app.services.ingestion.data_extraction.audio_extract`, but the module now lives under `data_extraction/media/`. Whisper/librosa are not in `requirements.txt`.
- **Memory** – each gunicorn worker loads its own embedding model when BGE is used; keep `WEB_CONCURRENCY` low.
- `VERSION` and `VERSIONINDIGO` are maintained by hand and are not read by the code or Dockerfile.
