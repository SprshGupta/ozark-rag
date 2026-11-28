import asyncio
from dotenv import load_dotenv
load_dotenv()
import sys
from config.config import AppConfig, EmbeddingConfig, LLMConfig
sys.path.insert(0, AppConfig.PYTHON_PATH)  # Setting PYTHONPATH
import uvicorn
import json
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers import auth, user, tenant, agent, upload, ingest, search, deployment, mcp, teams, slack, metrics, credentials, health, feedback, fetch_urls, download
from routers.auth import get_current_user
from utils.db.db_connection import init_database
from contextlib import asynccontextmanager
from app.services.llm.llm_clients import LLMClients
from app.utils.logger_utils import logger
from app.utils.tasks.celery import start_celery_worker, stop_celery_worker
from app.utils.inits.inits import SearchInitializer, IngestionInitializer
from app.services.mcp.server import mcp_server
from app.utils.db.cache import populate_cache

# Configuration
PORT = AppConfig.PORT
origins = json.loads(AppConfig.ALLOW_ORIGINS)
API_PREFIX = "/api"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database on startup via lifespan event handler"""
    # ---------- LLM CLIENT ----------
    app.state.llm_client = LLMClients(provider=LLMConfig.Provider.OPENAI)

    # ---------- SHARED COMPONENTS ----------
    from app.services.ingestion.embedding.embedding import Embedding
    from app.services.ingestion.vector_store.vector_store import VectorStore
    app.state.embedding = Embedding(provider=EmbeddingConfig.Provider.OPENAI)
    app.state.vector_store = VectorStore()

    # ---- Ingestion initialization ----
    IngestionInitializer.initialize(app)

    # ---- Search initialization ----
    SearchInitializer.initialize(app)

    try:
        await init_database()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.warning(f"Database initialization failed: {e}")

    asyncio.create_task(populate_cache())
    logger.info("Credentials cache population started in background")

    # Start Celery worker
    try:
        start_celery_worker()
        logger.info("Celery worker started successfully")
    except Exception as e:
        logger.error(f"Warning: Failed to start Celery worker: {e}")

    # Start MCP session manager (initializes the task group required for HTTP transport)
    logger.info("MCP session manager starting")
    async with mcp_server.session_manager.run():
        yield
    logger.info("MCP session manager stopped")

    # Cleanup on shutdown
    try:
        stop_celery_worker()
        logger.info("Celery worker stopped")
    except Exception as e:
        logger.error(f"Error stopping Celery worker: {e}")

app = FastAPI(
    title="IntelliRAG API",
    description="A modular, production-grade Retrieval-Augmented Generation (RAG) platform",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=f"{API_PREFIX}/docs",
    redoc_url=f"{API_PREFIX}/redoc",
    openapi_url=f"{API_PREFIX}/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include all routers under API_PREFIX
app.include_router(health.router, prefix=API_PREFIX)
app.include_router(auth.router, prefix=API_PREFIX)
protected_dependencies = [Depends(get_current_user)]
app.include_router(user.router, prefix=API_PREFIX, dependencies=protected_dependencies)
app.include_router(tenant.router, prefix=API_PREFIX, dependencies=protected_dependencies)
app.include_router(agent.router, prefix=API_PREFIX, dependencies=protected_dependencies)
app.include_router(upload.router, prefix=API_PREFIX, dependencies=protected_dependencies)
# Teams bot — ALL bot routes in one router, NO JWT auth. Registered BEFORE ingest (wildcard conflict)
app.include_router(teams.router, prefix=API_PREFIX)
# Slack bot — webhook + no JWT auth
app.include_router(slack.router, prefix=API_PREFIX)
app.include_router(ingest.router, prefix=API_PREFIX, dependencies=protected_dependencies)
app.include_router(fetch_urls.router, prefix=API_PREFIX, dependencies=protected_dependencies)
app.include_router(search.router, prefix=API_PREFIX)
app.include_router(deployment.router, prefix=API_PREFIX)
app.include_router(mcp.router, prefix=API_PREFIX)
app.include_router(metrics.router, prefix=API_PREFIX, dependencies=protected_dependencies)
# SECURITY: /api-keys routes disabled. `GET /api-keys/list?tenant_id=` returned plaintext
# provider keys for any caller-supplied tenant_id (no ownership check), and /create let anyone
# add/overwrite keys. Re-enable only after adding a proper ownership check and removing the
# api_key value from the response. See IntelliRAG Improvement Plan, Problem 3.
# app.include_router(credentials.router, prefix=API_PREFIX, dependencies=protected_dependencies)
app.include_router(feedback.router, prefix=API_PREFIX, dependencies=protected_dependencies)
# SECURITY: raw SQLite database download disabled (token-only, no role check — any registered
# user could download the whole multi-tenant DB). Re-enable behind an admin-only check if needed.
# app.include_router(download.router, prefix=API_PREFIX, dependencies=protected_dependencies)


# MCP sub-app is mounted after lifespan initializes the session manager
# (see lifespan function above — it calls mcp_server.streamable_http_app()
# and starts session_manager.run() so the task group is ready)
from starlette.middleware.cors import CORSMiddleware as StarletteCORSMiddleware

# Wrap the MCP sub-app with CORS middleware so that remote clients
# (e.g. MCP Inspector running on a different machine) can connect.
_mcp_app = mcp_server.streamable_http_app()
_mcp_app.add_middleware(
    StarletteCORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/mcp", _mcp_app)

if __name__ == "__main__":
    logger.info(f"Starting the intellirag application on: 0.0.0.0:{PORT}")
    uvicorn.run("main:app", host="0.0.0.0", port=PORT)
