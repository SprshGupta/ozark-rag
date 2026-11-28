"""
Teams Bot router — IntelliRAG

All Teams-related endpoints live here (no JWT auth on any of these):
  POST /api/messages               — Microsoft Bot Framework webhook
  GET  /api/data/files/{filename}  — Serve bot-downloaded files for citation links
  POST /api/data/ingest/internal   — Ingest files/URLs sent by the bot
  POST /api/search/internal        — RAG search called by the bot
  GET  /privacy / /termsofuse      — Required by Bot Framework registration
"""

# ── Standard library ──────────────────────────────────────────────────────────
from datetime import datetime, timezone
from typing import Optional
import os
import uuid
import traceback
from pathlib import Path
from urllib.parse import urlparse

# ── Web framework ──────────────────────────────────────────────────────────────
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse
from dotenv import load_dotenv

# ── Bot Framework ──────────────────────────────────────────────────────────────
from botbuilder.core import BotFrameworkAdapter, BotFrameworkAdapterSettings
from botframework.connector.auth import ClaimsIdentity, AuthenticationConstants
from botbuilder.schema import Activity

# ── Bot service ────────────────────────────────────────────────────────────────
from app.services.teams import TeamsBot

# ── Schemas ────────────────────────────────────────────────────────────────────
from schemas.ingest import (
    DataSource,
    DataSourceStatus,
    DocumentType,
    SourceType,
)
from schemas.search import SearchRequest, SearchResponse, SearchResult

# ── DB helpers ─────────────────────────────────────────────────────────────────
from app.utils.db.data_source import create_data_source
from app.utils.db.ingestion import create_ingestion
from app.utils.db.agent import check_agent_exists, get_agent_by_id
from app.utils.db.tenant import check_tenant_exists

# ── Ingestion task ─────────────────────────────────────────────────────────────
from app.utils.tasks.ingestion_task import process_ingestion_task

# ── Search dependencies ────────────────────────────────────────────────────────
from app.utils.state.app_state_utils import get_retriever, get_response_generator
from app.routers.search import (
    _resolve_llm_provider,
    _resolve_llm_model,
    _resolve_embedding_provider,
    _resolve_embedding_model,
    _resolve_llm_routing,
)

# ── Logger ─────────────────────────────────────────────────────────────────────
from app.utils.logger_utils import logger

# ─────────────────────────────────────────────────────────────────────────────
# Router & env
# ─────────────────────────────────────────────────────────────────────────────
router = APIRouter()

# teams.py is at: intellirag/app/routers/teams.py
# parents[0] = intellirag/app/routers/
# parents[1] = intellirag/app/
# parents[2] = intellirag/  <-- project root with .env
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"

# Local temp dir for bot-downloaded files
BOT_TMP = Path("/tmp/intellirag_bot")

# ─────────────────────────────────────────────────────────────────────────────
# Bot Framework adapter (lazy-init)
# ─────────────────────────────────────────────────────────────────────────────
_adapter = None
_bot = None


def get_adapter():
    global _adapter, _bot
    if _adapter is None:
        load_dotenv(dotenv_path=ENV_PATH, override=True)
        app_id = os.environ.get("BOT_APP_ID")
        app_password = os.environ.get("BOT_APP_PASSWORD")
        tenant_id = os.environ.get("TENANT_ID")

        logger.info(f"Loading .env from: {ENV_PATH} | exists: {ENV_PATH.exists()}")
        logger.info(f"BOT_APP_ID resolved to: {app_id[:5] + '...' if app_id else 'NONE'}")
        logger.info(f"TENANT_ID resolved to: {tenant_id[:5] + '...' if tenant_id else 'NONE'}")

        settings = BotFrameworkAdapterSettings(
            app_id,
            app_password,
            channel_auth_tenant=tenant_id,
        )
        _adapter = BotFrameworkAdapter(settings)
        _bot = TeamsBot()
    return _adapter, _bot


# ─────────────────────────────────────────────────────────────────────────────
# Helper — document type from file extension
# ─────────────────────────────────────────────────────────────────────────────
def _doc_type_from_path(path: str) -> Optional[DocumentType]:
    ext = Path(path).suffix.lstrip(".").lower()
    try:
        return DocumentType(ext)
    except ValueError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Helper — regenerate starter questions in background
# ─────────────────────────────────────────────────────────────────────────────
async def _regen_starter_questions(agent_id: str, trigger: str = "add"):
    try:
        from app.utils.db import agent as agent_db
        from app.services.agent.agent import Agent
        agent_data = await agent_db.get_agent_by_id(agent_id)
        agent = Agent(agent_id=agent_id)
        questions = await agent.questions.smart_generate_starter_questions(
            agent_id=agent_id,
            agent_name=agent_data.name,
            agent_description=agent_data.description,
            agent_type=agent_data.type or "rag",
            trigger=trigger,
            existing_questions=agent_data.starter_questions,
            llm_provider=agent_data.llm_provider.provider if agent_data.llm_provider else None,
        )
        if questions:
            await agent.questions.update_agent_starter_questions(agent_id, questions)
    except Exception as e:
        logger.error(f"[bot] Starter question regen failed: {e}", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# Bot Framework webhook — POST /api/messages
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/messages")
async def messages(req: Request):
    try:
        adapter, bot = get_adapter()
        body = await req.json()
        logger.info(f"Received Teams Payload: {body}")

        activity = Activity().deserialize(body)
        auth_header = req.headers.get("Authorization", "")
        logger.info(f"Auth Header Present: {bool(auth_header)}")

        if not auth_header and activity.channel_id == "emulator":
            identity = ClaimsIdentity({}, True, AuthenticationConstants.ANONYMOUS_AUTH_TYPE)
            response = await adapter.process_activity_with_identity(activity, identity, bot.on_turn)
        else:
            response = await adapter.process_activity(activity, auth_header, bot.on_turn)
        if response:
            return Response(
                content=response.body,
                status_code=response.status,
                media_type="application/json",
            )
        return Response(status_code=200)

    except Exception:
        error_msg = traceback.format_exc()
        logger.error(f"Error processing Teams message: {error_msg}")
        return Response(content=error_msg, status_code=500)


# ─────────────────────────────────────────────────────────────────────────────
# File serving — GET /api/data/files/{filename}
# Serves bot-downloaded files so citation links are clickable in Teams.
# ─────────────────────────────────────────────────────────────────────────────
@router.get("/data/files/{filename}")
async def serve_bot_file(filename: str):
    file_path = BOT_TMP / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if BOT_TMP not in file_path.parents:
        raise HTTPException(status_code=403, detail="Forbidden")
    return FileResponse(str(file_path), filename=filename)


# ─────────────────────────────────────────────────────────────────────────────
# Internal ingest — POST /api/data/ingest/internal
# Called by the bot to ingest files/URLs. No JWT auth.
# MUST be registered before /data/ingest/{ingest_id} (wildcard conflict).
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/data/ingest/internal", status_code=201)
async def bot_ingest_internal(
    payload: dict,
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    source_url = (payload.get("source_url") or "").strip()
    tenant_id = payload.get("tenant_id") or os.environ.get("BOT_TENANT_ID")
    agent_id = payload.get("agent_id") or os.environ.get("BOT_AGENT_ID")

    if not source_url:
        raise HTTPException(status_code=400, detail="source_url is required")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="tenant_id is required")
    if not agent_id:
        raise HTTPException(status_code=400, detail="agent_id is required")

    if not await check_agent_exists(agent_id):
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found")
    if not await check_tenant_exists(tenant_id):
        raise HTTPException(status_code=404, detail=f"Tenant '{tenant_id}' not found")

    ingest_id = str(uuid.uuid4())
    source_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)

    parsed = urlparse(source_url)
    doc_type = _doc_type_from_path(parsed.path)
    src_type = SourceType.document if doc_type else SourceType.web_url
    if not doc_type:
        doc_type = DocumentType.html

    source_obj = DataSource(
        source_id=source_id,
        agent_id=agent_id,
        tenant_id=tenant_id,
        source_url=source_url,
        source_type=src_type,
        document_type=doc_type,
        status=DataSourceStatus.active,
        created_at=now,
        created_by=None,
    )
    try:
        await create_data_source(source_obj)
    except Exception as e:
        logger.error(f"[bot-ingest] create_data_source failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to save data source: {e}")

    stages = {k: {"status": "pending", "started_at": None, "completed_at": None, "error": None}
              for k in ("data_extraction", "chunking", "embedding", "vector_store")}
    try:
        await create_ingestion(
            ingest_id=ingest_id,
            source_id=source_id,
            tenant_id=tenant_id,
            agent_id=agent_id,
            stages=stages,
            vector_db=None,
            created_by=None,
        )
    except Exception as e:
        logger.error(f"[bot-ingest] create_ingestion failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to create ingestion: {e}")

    ingest_request_dict = {
        "ingest_id": ingest_id,
        "source": {
            "source_id": source_id,
            "agent_id": agent_id,
            "tenant_id": tenant_id,
            "source_url": source_url,
            "source_type": src_type.value,
            "document_type": doc_type.value,
            "status": DataSourceStatus.active.value,
            "created_at": now.isoformat(),
        },
        "tenant_id": tenant_id,
        "agent_id": agent_id,
        "created_at": now.isoformat(),
        "embedding_provider": {"provider": "openai", "model": "text-embedding-3-small"},
        "vector_db": None,
    }
    try:
        task = process_ingestion_task.delay(ingest_id, ingest_request_dict)
        logger.info(f"[bot-ingest] Task dispatched: {task.id} ingest_id={ingest_id}")
    except Exception as e:
        logger.error(f"[bot-ingest] Task dispatch failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to dispatch ingestion task: {e}")

    background_tasks.add_task(_regen_starter_questions, agent_id=agent_id, trigger="add")
    return {
        "ingest_id": ingest_id,
        "source_id": source_id,
        "message": f"Ingestion started. Task ID: {task.id}",
        "status": "pending",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Internal search — POST /api/search/internal
# Called by the bot for RAG Q&A. No JWT auth.
# MUST be registered before /search/{search_id} (wildcard conflict).
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/search/internal", response_model=SearchResponse, status_code=200)
async def internal_search(
    search_request: SearchRequest,
    retriever=Depends(get_retriever),
    response_generator=Depends(get_response_generator),
):
    """Internal search endpoint for the Teams bot — no auth required."""
    import re as _re

    search_id = str(uuid.uuid4())
    start_time = datetime.now(timezone.utc)
    logger.info ("we are in search/internal API ")
    # Print all incoming request data
    logger.info("=== INCOMING REQUEST DATA ===")
    logger.info(f"Full Request: {search_request.model_dump()}")
    logger.info(f"Search ID: {search_id}")
    logger.info(f"Start Time: {start_time}")
    logger.info("=============================")

    chat_history_list = None
    if search_request.chat_history:
        chat_history_list = [{"role": m.role, "content": m.content} for m in search_request.chat_history]

    llm_provider = _resolve_llm_provider(search_request)
    embedding_provider = _resolve_embedding_provider(search_request)
    llm_routing = _resolve_llm_routing(search_request)
    agent_base_prompt = search_request.system_prompt
    prompt_source = "request"
    if not agent_base_prompt:
        try:
            agent_data = await get_agent_by_id(search_request.agent_id)
            if agent_data and agent_data.prompts and agent_data.prompts.system_prompt:
                agent_base_prompt = agent_data.prompts.system_prompt
                prompt_source = "agent_db"
        except Exception as e:
            logger.warning(f"[TEAMS-SEARCH] Could not fetch agent system prompt: {e}")
    logger.info(f"[TEAMS-SEARCH] system_prompt source={prompt_source} | active={bool(agent_base_prompt)} | preview={str(agent_base_prompt)[:80] if agent_base_prompt else 'None'}")

    logger.info(
        f"[TEAMS-SEARCH] provider={llm_provider or 'openai'} | "
        f"model={_resolve_llm_model(search_request, llm_provider)} | "
        f"routing={llm_routing} | "
        f"embedding_provider={embedding_provider or 'openai'} | "
        f"agent_id={search_request.agent_id}"
    )

    result = await response_generator.generate_with_llm(
        query=search_request.query,
        chat_history=chat_history_list,
        retriever=retriever,
        tenant_id=search_request.tenant_id,
        agent_id=search_request.agent_id,
        top_k=search_request.top_k,
        llm_provider=llm_provider,
        embedding_provider=embedding_provider,
        llm_routing=llm_routing,
        agent_base_prompt=agent_base_prompt,
        include_summary=search_request.summary_prompt,
        include_followup=search_request.followup_questions,
    )

    raw_answer = result.get("answer", "")
    sources_data = result.get("sources_data", [])

    # Extract follow-up questions
    follow_up_questions = []
    answer = raw_answer
    split_marker = _re.split(r'(?i)follow[- ]?up questions?\s*:', raw_answer, maxsplit=1)
    if len(split_marker) == 2:
        answer = split_marker[0].rstrip()
        fup_block = split_marker[1].strip()
        questions = _re.findall(
            r'(?:^|\n)\s*(?:\d+[.)]\s*|[-•]\s*)(.+?)(?=\n\s*(?:\d+[.)]\s*|[-•]\s*)|$)',
            fup_block,
            flags=_re.DOTALL,
        )
        follow_up_questions = [q.strip() for q in questions if q.strip()][:3]

    end_time = datetime.now(timezone.utc)
    search_time_ms = (end_time - start_time).total_seconds() * 1000

    final_results = []
    for item in sources_data:
        chunk_id = item.get("chunk_id")
        citation_number = item.get("citation_number")
        doc_id = chunk_id if chunk_id else (str(citation_number) if citation_number is not None else "")
        final_results.append(SearchResult(
            document_id=doc_id,
            document_text=item.get("text", ""),
            score=item.get("relevance", 0.0) or 0.0,
            metadata={
                **item.get("metadata", {}),
                "source": item.get("source", "Unknown"),
            }
        ))

    return SearchResponse(
        search_id=search_id,
        query=search_request.query,
        agent_id=search_request.agent_id,
        tenant_id=search_request.tenant_id,
        results=final_results,
        answer=answer,
        follow_up_questions=follow_up_questions if follow_up_questions else None,
        total_results=len(final_results),
        search_time_ms=search_time_ms,
        created_at=end_time.isoformat(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Bot Framework registration pages
# ─────────────────────────────────────────────────────────────────────────────
@router.get("/privacy")
async def privacy():
    return Response(content="<h1>Privacy Policy</h1><p>Placeholder privacy policy.</p>", media_type="text/html")


@router.get("/termsofuse")
async def terms_of_use():
    return Response(content="<h1>Terms of Use</h1><p>Placeholder terms of use.</p>", media_type="text/html")