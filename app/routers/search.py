import asyncio
import base64
import fitz  # PyMuPDF
import os
import re
import tempfile
from datetime import datetime,timezone
from typing import List, Optional
from urllib.parse import urlparse
import uuid

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, HTTPException, Header, Query

from app.config.config import LLMConfig, StorageConfig
from schemas.search import (
    SearchHistoryResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)

from fastapi.responses import StreamingResponse
import json
import uuid
from datetime import datetime, timezone


from app.utils.state.app_state_utils import get_retriever, get_response_generator
from app.utils.storage.storage import Storage
from fastapi import Depends
from utils.db import deployment as deployment_db
from app.routers.auth import get_current_user
from app.utils.logger_utils import logger
from app.services.llm.tools.rag import retrieve_documents
from app.services.search.re_rank.llm_reranker import llm_rerank_and_diversify

router = APIRouter(prefix="/search", tags=["search"])


async def _fetch_pdf_pages_as_b64(pdf_url: str, page_numbers: list) -> dict:
    """
    Download a PDF from a URL, extract the requested pages as individual PDF files,
    and return a dict mapping page_number → base64-encoded PDF bytes.

    The frontend can display each value directly as:
        <iframe src="data:application/pdf;base64,<value>" />
    """
    result = {}
    try:
        tmp_path = await Storage.download_to_temp(pdf_url, suffix='.pdf')
        try:
            with open(tmp_path, 'rb') as f:
                pdf_bytes = f.read()
        finally:
            os.unlink(tmp_path)

        src_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for page_num in page_numbers:
            try:
                # Create a new single-page PDF from the source page (0-indexed)
                single_page_doc = fitz.open()
                single_page_doc.insert_pdf(src_doc, from_page=page_num - 1, to_page=page_num - 1)
                page_pdf_bytes = single_page_doc.tobytes()
                single_page_doc.close()
                result[page_num] = base64.b64encode(page_pdf_bytes).decode("utf-8")
            except Exception as e:
                logger.warning(f"Failed to extract page {page_num} from {pdf_url}: {e}")
        src_doc.close()
    except Exception as e:
        logger.warning(f"Failed to download PDF for page extraction ({pdf_url}): {e}")
    return result


async def _build_page_images_b64(sources_data: list) -> dict:
    """Group unique (pdf_url, page_num) pairs from sources_data, download each PDF
    once, and return a dict mapping str(page_number) → base64-encoded PDF page."""
    pdf_to_pages: dict = {}
    for s in sources_data:
        page = s.get("page")
        src = s.get("source", "")
        if page is not None and urlparse(src).path.lower().endswith(".pdf"):
            pdf_to_pages.setdefault(src, set()).add(page)

    page_images_b64: dict = {}
    for pdf_url, pages_needed in pdf_to_pages.items():
        fetched = await _fetch_pdf_pages_as_b64(pdf_url, list(pages_needed))
        for pg, b64_img in fetched.items():
            page_images_b64[str(pg)] = b64_img

    logger.info(f"Encoded {len(page_images_b64)} page image(s) as base64")
    return page_images_b64


# In-memory storage (replace with actual database in production)
searches_db = {}






def _resolve_llm_provider(search_request: SearchRequest) -> Optional[str]:
    if search_request.llm_provider and search_request.llm_provider.provider:
        provider_value = search_request.llm_provider.provider
        return provider_value.value if hasattr(provider_value, "value") else str(provider_value)
    return None


def _resolve_llm_model(search_request: SearchRequest, provider: Optional[str]) -> str:
    """Return the model to use for cost tracking.
    Priority: explicit model in request → provider default → openai default."""

    if search_request.llm_provider and search_request.llm_provider.model:
        model_value = search_request.llm_provider.model
        return model_value.value if hasattr(model_value, "value") else str(model_value)
    return LLMConfig.DefaultModelConfig.DEFAULT_MODEL_BY_PROVIDER.get(provider or "openai", "gpt-4o-mini")


def _resolve_embedding_provider(search_request: SearchRequest) -> None:
    if search_request.embedding_provider and search_request.embedding_provider.provider:
        provider_value = search_request.embedding_provider.provider
        return provider_value.value if hasattr(provider_value, "value") else str(provider_value)
    return None

def _resolve_embedding_model(embedding_provider: str, search_request: SearchRequest)->str:
        embedding_model = "text-embedding-3-small"  # Default OpenAI
        if embedding_provider:
            if embedding_provider == "bge":
                embedding_model = "BAAI/bge-large-en-v1.5"
            elif embedding_provider == "openai":
                # Check if specific model is set, otherwise use default
                if hasattr(search_request.embedding_provider, 'model') and search_request.embedding_provider.model:
                    embedding_model = search_request.embedding_provider.model.value if hasattr(search_request.embedding_provider.model, 'value') else str(search_request.embedding_provider.model)
            elif embedding_provider == "unistack":
                if hasattr(search_request.embedding_provider, 'model') and search_request.embedding_provider.model:
                    embedding_model = search_request.embedding_provider.model.value if hasattr(search_request.embedding_provider.model, 'value') else str(search_request.embedding_provider.model)
                else:
                    embedding_model = "intellirag-text-embedding-3-small"
        return embedding_model

def _resolve_llm_routing(search_request: SearchRequest) -> Optional[bool]:
    if search_request.llm_routing is None:
        return None
    routing_value = search_request.llm_routing
    if hasattr(routing_value, "value"):
        routing_value = routing_value.value
    return str(routing_value).lower() == "true"


@router.post("", response_model=SearchResponse, status_code=200)
async def search(
    search_request: SearchRequest,
    retriever = Depends(get_retriever),
    response_generator = Depends(get_response_generator),
    current_user: dict = Depends(get_current_user),
):
    """
    Perform semantic search and generate answer.
    
    This endpoint triggers the complete search pipeline:
    1. Query normalization
    2. Retrieval from vector store
    3. Re-ranking
    4. Response generation (LLM)
    5. Post-processing
    """
    search_id = str(uuid.uuid4())
    start_time = datetime.now(timezone.utc)
    
    # In production, this would:
    # 1. Normalize the query
    # 2. Retrieve from vector store using agent_id and tenant_id
    # 3. Re-rank results
    # 4. Generate answer using LLM
    # 5. Post-process the response
    
    # Mock results for demonstration
    # mock_results = [
    #     SearchResult(
    #         document_id=f"doc_{i}",
    #         document_text=f"Sample document text {i} related to: {search_request.query}",
    #         score=0.95 - (i * 0.05),
    #         metadata={"page": i, "source": "example.pdf"}
    #     )
    #     for i in range(min(search_request.top_k, 5))
    # ]
    
    # mock_answer = f"Based on the search results, here's an answer to your query: {search_request.query}"


    # =====================================================
    # STAGE 1: QUERY NORMALIZATION (TO BE ADDED)
    # -----------------------------------------------------
    # normalized_query = query_normalizer.normalize(
    #     query=search_request.query,
    #     tenant_id=search_request.tenant_id,
    #     agent_id=search_request.agent_id
    # )
    #
    # For now, use raw query

    normalized_query = search_request.query

    # =====================================================

    # =====================================================
    # STAGE 2: RETRIEVAL - REMOVED (Now handled by tool calls in LLM)
    # =====================================================

    # =====================================================
    # STAGE 3: RE-RANKING - REMOVED (Now handled by tool calls in LLM)
    # =====================================================

    # =====================================================
    # STAGE 4: ANSWER GENERATION (with tool calls)
    # -----------------------------------------------------
    # Convert chat_history from Pydantic models to dicts if provided
    chat_history_list = None
    if search_request.chat_history:
        chat_history_list = [{"role": msg.role, "content": msg.content} for msg in search_request.chat_history]

    llm_provider = _resolve_llm_provider(search_request)
    embedding_provider = _resolve_embedding_provider(search_request)
    llm_routing = _resolve_llm_routing(search_request)

    logger.info(
        f"[SEARCH] provider={llm_provider or 'openai'} | "
        f"model={_resolve_llm_model(search_request, llm_provider)} | "
        f"routing={llm_routing} | "
        f"embedding_provider={embedding_provider or 'openai'} | "
        f"agent_id={search_request.agent_id}"
    )

    agent_base_prompt = search_request.system_prompt
    # Generate answer with tool calls - no contexts needed, tool will retrieve
    result = await response_generator.generate_with_llm(
        query=normalized_query,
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


    # Extract answer and sources_data from result
    answer = result.get("answer", "")


    sources_data = result.get("sources_data", [])

    logger.info("GENERATED ANSWER:")
    logger.info(answer)
    logger.info("SOURCES DATA:")
    logger.info(sources_data)



    # =====================================================

    # =====================================================
    # STAGE 5: POST-PROCESSING - Format sources from tool result
    # =====================================================
    end_time = datetime.now(timezone.utc)
    search_time_ms = (end_time - start_time).total_seconds() * 1000

    # =====================================================
    # FORMAT SOURCES from sources_data returned by tool
    # =====================================================
    final_results = []

    for source_item in sources_data:
        # source_item already has all the formatted data from the tool
        # Convert citation_number to string if used as document_id fallback
        chunk_id = source_item.get("chunk_id")
        citation_number = source_item.get("citation_number")
        document_id = chunk_id if chunk_id else (str(citation_number) if citation_number is not None else "")
        
        search_result = SearchResult(
            document_id=document_id,
            document_text=source_item.get("text", ""),
            score=source_item.get("relevance"),
            metadata={
                **source_item.get("metadata", {}),
                "source": source_item.get("source", "Unknown"),
                "source_type": source_item.get("source_type", "document"),
                "page": source_item.get("page"),
                "distance": source_item.get("distance", 0),
                "citation_number": source_item.get("citation_number"),
                "text_preview": source_item.get("text_preview", ""),
                **({"url": source_item.get("url")} if source_item.get("url") else {})
            }
        )
        final_results.append(search_result)


    logger.info("FINAL RESULTS:")
    logger.info(final_results)
    
    search_data = {
        "search_id": search_id,
        "query": search_request.query,
        "agent_id": search_request.agent_id,
        "tenant_id": search_request.tenant_id,
        "results": final_results,
        "answer": answer,
        "total_results": len(final_results),
        "search_time_ms": search_time_ms,
        "created_at": end_time.isoformat()
    }
    searches_db[search_id] = search_data
    
    return SearchResponse(
        search_id=search_id,
        query=search_request.query,
        agent_id=search_request.agent_id,
        tenant_id=search_request.tenant_id,
        results=final_results,
        answer=answer,
        total_results=len(final_results),
        search_time_ms=search_time_ms,
        created_at=search_data["created_at"]
    )


@router.post("/rag", response_model=SearchResponse, response_model_exclude_none=True, status_code=200)
async def rag_search(
    search_request: SearchRequest,
    retriever = Depends(get_retriever),
    current_user: dict = Depends(get_current_user),
):
    """
    Retrieve top-k results from the vector store without LLM generation.
    """
    search_id = str(uuid.uuid4())
    start_time = datetime.now(timezone.utc)

    normalized_query = search_request.query
    embedding_provider = _resolve_embedding_provider(search_request)

    # Fetch 2× top_k candidates, then LLM-rerank + diversify down to top 5
    rag_result = await retrieve_documents(
        query=normalized_query,
        retriever=retriever,
        tenant_id=search_request.tenant_id,
        agent_id=search_request.agent_id,
        top_k=search_request.top_k * 2,
        embedding_provider=embedding_provider,
    )

    reranked_sources = await llm_rerank_and_diversify(
        query=normalized_query,
        documents=[
            {
                "content": s.get("text", ""),
                "metadata": s.get("metadata", {}),
                "distance": s.get("distance", 0),
            }
            for s in rag_result.get("sources_data", [])
        ],
        top_n=search_request.top_k,
        tenant_id=search_request.tenant_id,
    )

    # Rebuild sources_data from reranked documents
    sources_data = []
    for i, doc in enumerate(reranked_sources, start=1):
        content = doc.get("content", "")
        metadata = doc.get("metadata", {})
        distance = doc.get("distance", 0)
        source = Storage.Aws.presign_url(metadata.get("source", "Unknown"))
        is_url = source.startswith("http://") or source.startswith("https://")
        source_type = "url" if is_url else ("pdf" if source.lower().endswith(".pdf") else "document")
        entry = {
            "citation_number": i,
            "text": content,
            "text_preview": content[:200] + "..." if len(content) > 200 else content,
            "source": source,
            "source_type": source_type,
            "metadata": metadata,
            "page": metadata.get("page"),
            "chunk_id": metadata.get("chunk_id") or metadata.get("id"),
            "relevance": 1.0 - distance if distance is not None else None,
            "distance": distance,
        }
        if is_url:
            entry["url"] = source
        sources_data.append(entry)
    final_results = []

    for source_item in sources_data:
        chunk_id = source_item.get("chunk_id")
        citation_number = source_item.get("citation_number")
        document_id = chunk_id if chunk_id else (str(citation_number) if citation_number is not None else "")
        relevance = source_item.get("relevance")
        distance = source_item.get("distance")
        score = relevance if relevance is not None else (1.0 - distance if distance is not None else 0.0)

        search_result = SearchResult(
            document_id=document_id,
            document_text=source_item.get("text", ""),
            score=score,
            metadata={
                **source_item.get("metadata", {}),
                "source": source_item.get("source", "Unknown"),
                "source_type": source_item.get("source_type", "document"),
                "page": source_item.get("page"),
                "distance": distance if distance is not None else 0,
                "citation_number": citation_number,
                "text_preview": source_item.get("text_preview", ""),
                **({"url": source_item.get("url")} if source_item.get("url") else {})
            }
        )
        final_results.append(search_result)

    end_time = datetime.now(timezone.utc)
    search_time_ms = (end_time - start_time).total_seconds() * 1000

    search_data = {
        "search_id": search_id,
        "query": search_request.query,
        "agent_id": search_request.agent_id,
        "tenant_id": search_request.tenant_id,
        "results": final_results,
        "answer": None,
        "total_results": len(final_results),
        "search_time_ms": search_time_ms,
        "created_at": end_time.isoformat()
    }
    searches_db[search_id] = search_data

    return SearchResponse(
        search_id=search_id,
        query=search_request.query,
        agent_id=search_request.agent_id,
        tenant_id=search_request.tenant_id,
        results=final_results,
        answer=None,
        total_results=len(final_results),
        search_time_ms=search_time_ms,
        created_at=search_data["created_at"]
    )


def _extract_s3_bucket_key(s3_url: str) -> tuple[str, str]:
    parsed = urlparse(s3_url)
    if parsed.netloc.startswith("s3."):
        parts = parsed.path.lstrip("/").split("/", 1)
        return parts[0], parts[1] if len(parts) > 1 else ""
    match = re.match(r"^([^.]+)\.s3[.]([^.]+)\.amazonaws\.com$", parsed.netloc)
    bucket = match.group(1) if match else StorageConfig.Aws.DEFAULT_BUCKET
    return bucket, parsed.path.lstrip("/")


@router.get("/get-presigned-url")
async def get_presigned_url(url: str = Query(..., description="S3 object URL to presign")):
    """Generate a pre-signed URL for a private S3 object in this application's own bucket
    (expires in 1 hour)."""
    # SECURITY: only presign objects that live in this app's own S3 bucket. Previously this
    # accepted any URL containing "amazonaws.com" (a weak substring check) and would presign
    # ANY object in the account — any bucket, any tenant — with no ownership check.
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if not (host == "amazonaws.com" or host.endswith(".amazonaws.com")):
        raise HTTPException(status_code=400, detail="Not an S3 URL")
    try:
        bucket, key = _extract_s3_bucket_key(url)
        if not key or bucket != StorageConfig.Aws.DEFAULT_BUCKET:
            raise HTTPException(status_code=400, detail="URL is not an object in this application's storage bucket")
        s3_client = boto3.client(
            "s3",
            aws_access_key_id=StorageConfig.Aws.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=StorageConfig.Aws.AWS_SECRET_ACCESS_KEY,
            region_name=StorageConfig.Aws.AWS_REGION,
        )
        signed_url = s3_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=3600,
        )
        return {"url": signed_url}
    except (BotoCoreError, ClientError) as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{search_id}", response_model=SearchResponse)
async def get_search_result(
    search_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Get search result by ID"""
    if search_id not in searches_db:
        raise HTTPException(status_code=404, detail="Search not found")
    
    search_data = searches_db[search_id]
    return SearchResponse(
        search_id=search_data["search_id"],
        query=search_data["query"],
        agent_id=search_data["agent_id"],
        tenant_id=search_data["tenant_id"],
        results=[SearchResult(**result) for result in search_data["results"]],
        answer=search_data.get("answer"),
        total_results=search_data["total_results"],
        search_time_ms=search_data.get("search_time_ms"),
        created_at=search_data["created_at"]
    )


@router.get("", response_model=List[SearchHistoryResponse])
async def list_searches(
    tenant_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    current_user: dict = Depends(get_current_user),
):
    """List all searches, optionally filtered by tenant_id and agent_id"""
    searches = []
    for search_data in searches_db.values():
        if tenant_id and search_data["tenant_id"] != tenant_id:
            continue
        if agent_id and search_data["agent_id"] != agent_id:
            continue
        
        searches.append(SearchHistoryResponse(
            search_id=search_data["search_id"],
            query=search_data["query"],
            agent_id=search_data["agent_id"],
            tenant_id=search_data["tenant_id"],
            total_results=search_data["total_results"],
            created_at=search_data["created_at"]
        ))
    return searches



@router.post("/stream", status_code=200, dependencies=[])
async def search_stream(
    search_request: SearchRequest,
    retriever = Depends(get_retriever),
    response_generator = Depends(get_response_generator),
    authorization: Optional[str] = Header(None),
):
    """
    Perform semantic search and generate streaming answer.
    
    If deployment_slug is provided and deployment is public with require_auth=False,
    authentication is bypassed. Otherwise, authentication is required.
    """
    search_id = str(uuid.uuid4())
    start_time = datetime.now(timezone.utc)
    # print(f"Received streaming search request: {search_request.dict()}")
    # -----------------------------
    # DEPLOYMENT-BASED AUTH CHECK
    # -----------------------------
    # Check if deployment_slug is provided
    if search_request.deployment_slug:
        deployment = await deployment_db.get_deployment_by_slug(search_request.deployment_slug)
        
        # Check if authentication is required
        if not deployment.is_public and deployment.require_auth:
            # Try to get the current user if token is provided
            current_user = None
            if authorization and authorization.startswith("Bearer "):
                token = authorization.split(" ")[1]
                try:
                    current_user = await get_current_user(token)
                except HTTPException:
                    current_user = None
            
            # If no user is authenticated, return authentication required error
            if not current_user:
                raise HTTPException(
                    status_code=401,
                    detail={
                        "error": "authentication_required",
                        "message": "Please log in to access this chatbot"
                    }
                )

    # -----------------------------
    # STAGE 1: QUERY NORMALIZATION
    # -----------------------------
    normalized_query = search_request.query

    # -----------------------------
    # STAGE 2: RETRIEVAL - REMOVED (Now handled by tool calls in LLM)
    # -----------------------------

    # -----------------------------
    # STAGE 3: RE-RANKING - REMOVED (Now handled by tool calls in LLM)
    # -----------------------------

    # Helper function to sanitize text for JSON (from main.py reference)
    def sanitize_for_json(text, max_length=None):
        """Remove invalid UTF-8 and control characters that break JSON"""
        if not isinstance(text, str):
            return str(text)
        
        # Replace invalid UTF-8 with replacement character
        text = text.encode('utf-8', errors='replace').decode('utf-8', errors='replace')
        
        # Remove control characters except newlines and tabs
        text = ''.join(char for char in text if char == '\n' or char == '\t' or (ord(char) >= 32 or char == '\r'))
        
        # Remove problematic characters that can break JSON even after escaping
        # Replace smart quotes with regular quotes
        text = text.replace('"', '"').replace('"', '"').replace(''', "'").replace(''', "'")
        
        # Truncate if too long
        if max_length and len(text) > max_length:
            text = text[:max_length] + "..."
        
        return text

    # -----------------------------
    # FORMAT SOURCES - Will be populated from tool result
    # -----------------------------
    sources_data = []

    # -----------------------------
    # STREAM GENERATOR (SSE format like main.py)
    # -----------------------------
    llm_provider = _resolve_llm_provider(search_request)
    embedding_provider = _resolve_embedding_provider(search_request)
    llm_routing = _resolve_llm_routing(search_request)

    logger.info(
        f"[STREAM] provider={llm_provider or 'openai'} | "
        f"model={_resolve_llm_model(search_request, llm_provider)} | "
        f"routing={llm_routing} | "
        f"embedding_provider={embedding_provider or 'openai'} | "
        f"agent_id={search_request.agent_id}"
    )

    async def event_generator():
        # 1️⃣ START EVENT (matches main.py format)
        start_payload = {"type": "start", "message": "Starting response generation"}
        yield f"data: {json.dumps(start_payload, separators=(',', ':'))}\n\n"

        embedding_model = _resolve_embedding_model(embedding_provider, search_request)
        # Determine embedding model from provider

        # Convert chat_history from Pydantic models to dicts if provided
        chat_history_list = None
        if search_request.chat_history:
            chat_history_list = [{"role": msg.role, "content": msg.content} for msg in search_request.chat_history]

        # 2️⃣ STREAM ANSWER TOKENS (matches main.py format)
        full_response = ""
        agent_base_prompt = search_request.system_prompt
        actual_llm_model = _resolve_llm_model(search_request, llm_provider)
        async for token in response_generator.stream_with_llm(
            query=normalized_query,
            chat_history=chat_history_list,
            retriever=retriever,
            tenant_id=search_request.tenant_id,
            agent_id=search_request.agent_id,
            top_k=search_request.top_k,
            llm_provider=llm_provider,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            llm_routing=llm_routing,
            model_name=_resolve_llm_model(search_request, llm_provider),
            agent_base_prompt=agent_base_prompt,
            include_summary=search_request.summary_prompt,
            include_followup=search_request.followup_questions,
        ):
            if token.startswith("__resolved_model__:"):
                actual_llm_model = token[len("__resolved_model__:"):]
                model_payload = {"type": "model", "model": actual_llm_model}
                yield f"data: {json.dumps(model_payload, separators=(',', ':'))}\n\n"
                continue
            full_response += token
            # Format as SSE with proper JSON encoding (compact format like main.py)
            token_payload = {"type": "token", "content": token}
            yield f"data: {json.dumps(token_payload, separators=(',', ':'))}\n\n"
            await asyncio.sleep(0.03)
        
        # Get sources_data from the stream method (collected during tool calls)
        raw_sources_data = response_generator.get_last_sources_data()


        for source_item in raw_sources_data:
            sanitized_source = {
                "citation_number": source_item.get("citation_number"),
                "text": sanitize_for_json(source_item.get("text", ""), max_length=2000),
                "text_preview": sanitize_for_json(source_item.get("text_preview", ""), max_length=250),
                "source": sanitize_for_json(source_item.get("source", "Unknown"), max_length=500),
                "source_type": source_item.get("source_type", "document"),
                "metadata": {k: sanitize_for_json(v, max_length=200) if isinstance(v, str) else v for k, v in source_item.get("metadata", {}).items()},
                "page": source_item.get("page"),
                "chunk_id": source_item.get("chunk_id"),
                "relevance": source_item.get("relevance"),
                "distance": source_item.get("distance", 0)
            }
            
            # Add URL if present
            if source_item.get("url"):
                sanitized_source["url"] = source_item.get("url")
            
            sources_data.append(sanitized_source)

        # Build page images: group unique (pdf_url, page_num) pairs, download once per PDF
        page_images_b64 = await _build_page_images_b64(sources_data)

        # Build page_citations mapping: str(page_num) → [citation_numbers]
        page_citations: dict = {}
        for s in sources_data:
            page = s.get("page")
            src = s.get("source", "")
            citation_number = s.get("citation_number")
            if page is not None and urlparse(src).path.lower().endswith(".pdf") and citation_number is not None:
                page_key = str(page)
                page_citations.setdefault(page_key, []).append(citation_number)

        # 3️⃣ SOURCES EVENT (matches main.py format exactly)
        sources_payload = {"type": "sources", "sources": sources_data}
        
        try:
            # First attempt: Full sources with all text (compact JSON format)
            sources_json = json.dumps(sources_payload, ensure_ascii=False, separators=(',', ':'))
            
            # Check if JSON is too large (>100KB could cause issues)
            if len(sources_json) > 100000:
                logger.warning(f"⚠️  Sources JSON is very large ({len(sources_json)} bytes), trying simplified version...")
                raise ValueError("JSON too large")
            
            # Test if it's valid JSON by parsing it back
            json.loads(sources_json)
            
            yield f"data: {sources_json}\n\n"
            logger.info(f"✅ Sent sources payload ({len(sources_json)} bytes)")
            
        except Exception as e:
            # Fallback: Send minimal sources (URL + citation number only)
            logger.warning(f"❌ Failed to encode full sources: {str(e)}")
            logger.warning(f"🔄 Falling back to minimal sources (URLs only)")
            
            minimal_sources = []
            for source_item in raw_sources_data:
                minimal_dict = {
                    "citation_number": source_item.get("citation_number"),
                    "source": sanitize_for_json(source_item.get("source", "Unknown"), max_length=500),
                    "source_type": source_item.get("source_type", "document"),
                    "chunk_id": source_item.get("chunk_id"),
                    "text_preview": sanitize_for_json(source_item.get("text_preview", "")[:100], max_length=150) + "...",
                    "relevance": source_item.get("relevance")
                }
                
                # Add clickable URL field if it's a web URL
                if source_item.get("url"):
                    minimal_dict["url"] = source_item.get("url")
                
                minimal_sources.append(minimal_dict)
            
            try:
                minimal_payload = {"type": "sources", "sources": minimal_sources, "warning": "Full text unavailable"}
                minimal_json = json.dumps(minimal_payload, ensure_ascii=True, separators=(',', ':'))  # Use ASCII encoding as fallback
                yield f"data: {minimal_json}\n\n"
                logger.info(f"✅ Sent minimal sources payload ({len(minimal_json)} bytes)")
            except Exception as e2:
                # Last resort: No sources (empty array like in terminal output)
                logger.error(f"❌ Even minimal sources failed: {str(e2)}")
                error_payload = {"type": "sources", "sources": []}
                yield f"data: {json.dumps(error_payload, separators=(',', ':'))}\n\n"

        # 4️⃣ PAGE IMAGES EVENT — separate from sources to avoid size limit
        if page_images_b64:
            page_images_payload = {"type": "page_images", "page_images": page_images_b64, "page_citations": page_citations}
            page_images_json = json.dumps(page_images_payload, separators=(',', ':'))
            yield f"page_data: {page_images_json}\n\n"
            logger.info(f"Sent page_images event ({len(page_images_json)} bytes) for pages: {list(page_images_b64.keys())}")

        # 5️⃣ END EVENT (matches main.py format)
        end_time = datetime.now(timezone.utc)
        end_payload = {
            "type": "end",
            "message": "Response complete"
        }
        yield f"data: {json.dumps(end_payload, separators=(',', ':'))}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream"
    )
