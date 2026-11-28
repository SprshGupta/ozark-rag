# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

IntelliRAG is a multi-tenant, multi-agent Retrieval-Augmented Generation (RAG) platform built with FastAPI. It provides pluggable ingestion pipelines, vector store integrations, and LLM-based answer generation with cost/latency observability.

## Development Commands

### Running Locally

```bash
# Install dependencies
pip install -r requirements.txt
playwright install  # Required for web scraping

# Copy and configure environment
cp .env.example .env
# Edit .env with your values

# Start Redis (required for Celery task queue)
redis-server

# Run the API server (from project root)
cd app && uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at `http://localhost:8000/api/docs`

### Docker (Recommended)

```bash
docker-compose up -d
```

This starts Redis + the API service. SQLite and ChromaDB data are persisted in a Docker volume.

### No Test or Lint Configuration

There is currently no pytest, linting, or CI configuration. When adding tests, use `pytest` with `pytest-asyncio` for async endpoints.

## Architecture

### Request Flow

**Ingestion**: `POST /data/upload` → `POST /data/ingest` → Celery background task → extract → chunk → embed → index into vector DB → update agent metadata

**Search**: `POST /search` → load agent config → normalize query (LLM rewrite) → retrieve from vector DB → rerank → generate answer via LLM → track metrics

### Key Structural Concepts

- **Tenant → Agent → Data Sources**: Core hierarchy. Each tenant can have multiple agents; each agent has its own vector DB collection, LLM settings, chunking strategy, and system prompt.
- **Tenant config as defaults**: Agent configs inherit from tenant and can override per-field. When reading config, always check agent-level first, then fall back to tenant-level.
- **App state**: LLM clients, embedding models, vector stores, and search/ingestion services are initialized at startup and stored on FastAPI's `app.state`. Access via `request.app.state`.

### Service Layer (`app/services/`)

| Service | Purpose |
|---|---|
| `ingestion/` | Document extraction, chunking, embedding, vector store indexing |
| `search/` | Query normalization, retrieval, reranking, LLM response generation |
| `agent/` | Agent config CRUD and validation |
| `llm/` | Multi-provider LLM client abstraction (OpenAI, Llama, UniStack) |
| `metrics/` | Cost and latency tracking per agent/operation |
| `mcp/` | Model Context Protocol server exposing agent tools |

### Database (SQLite via aiosqlite)

All DB utilities are in `app/utils/db/`. The schema has these key tables: `tenants`, `users`, `agents`, `data_sources`, `ingestions`, `deployments`, `agent_metrics`, `credentials`.

All DB access is async. Connection pooling is handled in `app/utils/db/db_connection.py`.

### Authentication

JWT-based auth via `PyJWT`. Most routers require a valid token. Public endpoints: `/search`, `/teams`, `/slack`, `/mcp`, `/health`. The JWT middleware is applied in `app/main.py` when including routers.

### Vector Store Support

ChromaDB (local, default), Pinecone, Weaviate, Couchbase. The active vector store is determined by agent/tenant config and initialized at startup.

### Storage

Local filesystem or AWS S3, abstracted in `app/utils/storage/storage.py`. Configured via environment variables.

### Background Tasks

Celery with Redis broker. Ingestion jobs are queued as Celery tasks (`app/utils/tasks/ingestion_task.py`). The Celery worker must be running separately from the API server when not using Docker.

### MCP Integration

An MCP sub-application is mounted at `/mcp` using HTTP transport. It exposes agent search capabilities as MCP tools for LLM clients that support the Model Context Protocol.

## Environment Variables

Critical variables (see `.env.example` for full list):

```
SQLite_DB_PATH        # Path to SQLite database file
CHROMA_STORAGE_PATH   # Path for ChromaDB persistence
JWT_SECRET_KEY        # JWT signing key
OPENAI_API_KEY        # OpenAI API key
CELERY_BROKER_URL     # Redis URL (e.g., redis://localhost:6379/0)
PYTHON_PATH           # Absolute path to project root
```

Optional for S3 storage: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_S3_BUCKET`

Optional for UniStack (alternative LLM proxy): `UNISTACK_PROXY_BASE_URL`, `UNISTACK_PROXY_API_KEY`
