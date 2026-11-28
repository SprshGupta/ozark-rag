from datetime import datetime, timezone
from typing import List, Optional
import uuid
import tempfile
import os
import re
from pathlib import Path
import json
from urllib.parse import urlparse
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Depends, BackgroundTasks
from app.config.config import StorageConfig
from schemas.ingest import (
    DataSourceStatus,
    IngestRequest,
    IngestResponse,
    IngestStatusResponse,
    SourceType,
    DocumentType,
    StagesSchema,
    StageSchema,
    StatusEnum,
    VectorDBSchema,
    BulkIngestionRequest,
    BulkIngestionResponse,
    BulkIngestUrlItemResult,
)
from app.utils.storage.storage import Storage
from app.utils.logger_utils import logger
from app.utils.base_utils import is_valid_uuid
from app.utils.state.app_state_utils import (
    get_vector_store,
)
from app.utils.db.data_source import create_data_source, get_data_source_by_id, update_data_source, delete_data_source, get_all_data_sources, check_source_exists
from app.utils.db.ingestion import (
    create_ingestion,
    get_ingestion_by_id,
    get_all_ingestions,
    delete_ingestion as delete_ingestion_from_db,
    check_ingestion_exists_for_source,
)
from app.utils.db.agent import check_agent_exists, decrement_document_ingestions_count, increment_document_ingestions_count
from app.utils.db.tenant import check_tenant_exists
from app.utils.tasks.celery import CeleryTaskManager
from app.utils.tasks.ingestion_task import process_ingestion_task
from app.services.agent.agent import Agent
from app.routers.auth import get_current_user
from app.schemas.user import UserResponse, UserRole

router = APIRouter(prefix="/data", tags=["ingest"])


async def regenerate_starter_questions_background(agent_id: str, trigger: str = "add"):
    """Background task to regenerate starter questions after ingestion changes"""
    try:
        from app.utils.db import agent as agent_db
        agent_data = await agent_db.get_agent_by_id(agent_id)
        
        agent = Agent(agent_id=agent_id)
        questions = await agent.questions.smart_generate_starter_questions(
            agent_id=agent_id,
            agent_name=agent_data.name,
            agent_description=agent_data.description,
            system_prompt=agent_data.prompts.system_prompt if agent_data.prompts else None,
            agent_type=agent_data.type or 'rag',
            trigger=trigger,
            existing_questions=agent_data.starter_questions,
            llm_provider=agent_data.llm_provider.provider if agent_data.llm_provider else None,
        )
        
        if questions:  # Only update if questions were regenerated
            await agent.questions.update_agent_starter_questions(agent_id, questions)
            logger.info(f"Successfully regenerated starter questions for agent {agent_id} (trigger: {trigger})")
        else:
            logger.info(f"Keeping existing starter questions for agent {agent_id} (no regeneration needed)")
    except Exception as e:
        logger.error(f"Error regenerating starter questions in background for agent {agent_id}: {e}", exc_info=True)


def get_document_type_from_extension(filename: str) -> Optional[DocumentType]:
    """Get DocumentType enum from file extension"""
    if not filename:
        return None
    ext = Path(filename).suffix.lstrip('.').lower()
    try:
        return DocumentType(ext)
    except ValueError:
        return None

def build_default_ingest_payload():
    return {
        "source": {
            "source_url": "https://example.com",
            "agent_id": "agent_id"
        },
        "embedding_provider": {
            "provider": "unistack",
            "model": "intellirag-text-embedding-3-small"
        }
    }

DEFAULT_INGEST_PAYLOAD = json.dumps(build_default_ingest_payload())


@router.post("/ingest", response_model=IngestResponse, status_code=201)
async def trigger_ingestion(
    ingest_request: str = Form(
        DEFAULT_INGEST_PAYLOAD,
        description="JSON-encoded IngestRequest payload"
    ),
    file: Optional[UploadFile] = File(None),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    current_user: dict = Depends(get_current_user),
    # embedding_generator=Depends(get_embedding_generator),
    # vector_store=Depends(get_vector_store),
    # data_extractor=Depends(get_data_extractor),
    # chunking=Depends(get_chunking),
):
    """
    Trigger the full ingestion pipeline for a source.
    
    This endpoint triggers the complete ingestion flow:
    1. Data extraction (or file upload to S3 if file provided)
    2. Chunking
    3. Embedding
    4. Vector store indexing
    
    If a file is provided, it will be uploaded to S3 first, and the source_url
    will be set to the S3 URL, source_type to 'document', and document_type
    will be inferred from the file extension.
    """
    ingest_id = str(uuid.uuid4())

    # Parse the JSON string from the multipart form field into the Pydantic model
    try:
        ingest_request_data = json.loads(ingest_request)
        ingest_request = IngestRequest(**ingest_request_data)
    except Exception as e:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid ingest_request payload: {str(e)}",
        )
    
    # Auto-fill fields from authentication token
    current_time = datetime.now(timezone.utc)
    
    # Create UserResponse from current_user dict
    created_by_user = UserResponse(
        id=current_user["id"],
        name=current_user["name"],
        email=current_user["email"],
        mobile=current_user["mobile"],
        role=UserRole(current_user["role"]),
        tenant_id=ingest_request.tenant_id,
        is_active=True,
        last_login=None,
        created_at=None,
        updated_at=None
    )
    
    # Auto-fill ingest request fields from auth token
    ingest_request.created_at = current_time
    ingest_request.created_by = created_by_user

    # Validate and set agent_id - it must be provided either directly or in source.agent_id
    if not ingest_request.agent_id and not ingest_request.source.agent_id:
        raise HTTPException(
            status_code=400,
            detail="agent_id is required. Please provide it in the request (either in source.agent_id or agent_id field)."
        )
    
    # Set agent_id from source.agent_id if not provided directly
    if not ingest_request.agent_id:
        ingest_request.agent_id = ingest_request.source.agent_id
    elif not ingest_request.source.agent_id:
        # If agent_id is provided directly but not in source, copy it to source
        ingest_request.source.agent_id = ingest_request.agent_id

    # Auto-fill source fields from auth token
    ingest_request.source.tenant_id = ingest_request.tenant_id
    ingest_request.source.created_at = current_time
    ingest_request.source.created_by = created_by_user
    ingest_request.source.status = DataSourceStatus.active
    
    # Auto-determine source_type if not provided
    if not ingest_request.source.source_type:
        if file:
            # If file is provided, source_type will be set to document when file is processed
            ingest_request.source.source_type = SourceType.document
        elif ingest_request.source.source_url:
            # If only source_url is provided, assume it's a web_url
            ingest_request.source.source_type = SourceType.web_url
        else:
            raise HTTPException(
                status_code=400,
                detail="Either source_url or file must be provided"
            )
    
    # Calculate document_type for web_url source_type
    if ingest_request.source.source_type == SourceType.web_url:
        if ingest_request.source.source_url:
            # Extract extension from URL path
            parsed_url = urlparse(ingest_request.source.source_url)
            url_path = parsed_url.path
            if url_path:
                # Get document_type from URL extension if available
                document_type = get_document_type_from_extension(url_path)
                if document_type:
                    ingest_request.source.document_type = document_type
                else:
                    # Default to html if no valid extension found
                    ingest_request.source.document_type = DocumentType.html
            else:
                # No path in URL, default to html
                ingest_request.source.document_type = DocumentType.html
        else:
            # No source_url provided, default to html
            ingest_request.source.document_type = DocumentType.html
    
    # Ensure source_id exists
    if (
        not ingest_request.source.source_id
        or ingest_request.source.source_id == "string"
        or not is_valid_uuid(ingest_request.source.source_id)
    ):
        ingest_request.source.source_id = str(uuid.uuid4())

    logger.info(
        f"[INGEST] agent_id={ingest_request.agent_id} | "
        f"source_type={ingest_request.source.source_type} | "
        f"document_type={ingest_request.source.document_type} | "
        f"embedding_provider={ingest_request.embedding_provider.provider if ingest_request.embedding_provider else 'openai'} | "
        f"embedding_model={ingest_request.embedding_provider.model if ingest_request.embedding_provider else 'text-embedding-3-small'}"
    )

    # Handle file upload if provided
    if file:
        try:
            # Get file extension and document type
            raw_filename = file.filename or "upload"
            stem = Path(raw_filename).stem
            suffix = Path(raw_filename).suffix
            sanitized_stem = re.sub(r'[^a-zA-Z0-9]', '-', stem)
            filename = sanitized_stem + suffix
            
            document_type = get_document_type_from_extension(filename)
            if not document_type:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type. Extension: {Path(filename).suffix}"
                )
            
            # Save uploaded file to temporary location
            file_ext = Path(filename).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
                content = await file.read()
                tmp_file.write(content)
                tmp_path = tmp_file.name
            
            try:
                # Upload to S3
                # Generate destination path with tenant_id and unique filename
                destination_path = f"{StorageConfig.PathConfig.DOCUMENTS_PATH}/{ingest_request.tenant_id}/{ingest_request.agent_id}/{filename}"
                s3_url = await Storage.Aws.upload(
                    source_path=tmp_path,
                    destination_path=destination_path
                )
                
                # Update DataSource with S3 URL
                ingest_request.source.source_url = s3_url
                ingest_request.source.source_type = SourceType.document
                ingest_request.source.document_type = document_type
                ingest_request.source.status = DataSourceStatus.active  # File uploaded, status is active
                ingest_request.source.created_at = datetime.now(timezone.utc)
                
                logger.info(f"File uploaded to S3: {s3_url}")
            finally:
                # Clean up temporary file
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to upload file to S3: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=f"Failed to upload file to S3: {str(e)}"
            )
    
    # ========== SAVE DATA SOURCE TO DATABASE ==========
    # Save data source before data extraction
    try:
        # Try to get existing data source first
        try:
            existing_source = await get_data_source_by_id(ingest_request.source.source_id)
            # If exists, update it
            await update_data_source(ingest_request.source.source_id, {
                "source_url": ingest_request.source.source_url,
                "source_type": ingest_request.source.source_type,
                "document_type": ingest_request.source.document_type,
                "status": ingest_request.source.status,
            })
            logger.info(f"Data source updated in database: {ingest_request.source.source_id}")
        except HTTPException as e:
            if e.status_code == 404:
                # Doesn't exist, create it
                await create_data_source(ingest_request.source)
                logger.info(f"Data source saved to database: {ingest_request.source.source_id}")
            else:
                raise
    except Exception as e:
        logger.error(f"Failed to save/update data source: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save/update data source: {str(e)}"
        )
    
    # Initialize stages
    stages = {
        "data_extraction": {
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "error": None
        },
        "chunking": {
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "error": None
        },
        "embedding": {
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "error": None
        },
        "vector_store": {
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "error": None
        }
    }
    
    # Create ingestion in database
    agent_id = ingest_request.agent_id or ingest_request.source.agent_id
    try:
        await create_ingestion(
            ingest_id=ingest_id,
            source_id=ingest_request.source.source_id,
            tenant_id=ingest_request.tenant_id,
            agent_id=agent_id,
            stages=stages,
            vector_db=ingest_request.vector_db,
            created_by=ingest_request.created_by
        )
        logger.info(f"Ingestion created in database: {ingest_id}")
        await increment_document_ingestions_count(agent_id)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create ingestion in database: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create ingestion: {str(e)}"
        )
    
    # Convert IngestRequest to dictionary for Celery task
    # Convert Pydantic models to dict, handling datetime serialization
    ingest_request_dict = ingest_request.model_dump(mode='json')
    
    # Dispatch Celery task to process ingestion in background
    try:
        task = process_ingestion_task.delay(ingest_id, ingest_request_dict)
        task_id = task.id
        logger.info(f"Ingestion task dispatched: task_id={task_id}, ingest_id={ingest_id}")
    except Exception as e:
        logger.error(f"Failed to dispatch ingestion task: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to dispatch ingestion task: {str(e)}"
        )
    
    # Get initial ingestion data from database
    stored_ingestion_data = await get_ingestion_by_id(ingest_id)
    source_data = await get_data_source_by_id(ingest_request.source.source_id)
    
    # Convert stages dict to StagesSchema
    stages_dict = stored_ingestion_data["stages"]
    stages_schema = StagesSchema(
        data_extraction=StageSchema(**stages_dict["data_extraction"]),
        chunking=StageSchema(**stages_dict["chunking"]),
        embedding=StageSchema(**stages_dict["embedding"]),
        vector_store=StageSchema(**stages_dict["vector_store"]),
    )
    
    # # Regenerate starter questions in background after ingestion is created
    background_tasks.add_task(
        regenerate_starter_questions_background,
        agent_id=agent_id,
        trigger="add"
    )
    
    # Convert UserResponse to dict for Pydantic validation
    # Pydantic v2 sometimes has issues with nested model instances, so we pass as dict
    created_by_dict = None
    if ingest_request.created_by:
        if isinstance(ingest_request.created_by, UserResponse):
            created_by_dict = ingest_request.created_by.model_dump()
        elif isinstance(ingest_request.created_by, dict):
            created_by_dict = ingest_request.created_by
        else:
            # Try to convert to dict if it has model_dump method
            created_by_dict = ingest_request.created_by.model_dump() if hasattr(ingest_request.created_by, 'model_dump') else None
    
    # Build response data as dict first, then validate
    response_data = {
        "ingest_id": ingest_id,
        "source": source_data,
        "message": f"Ingestion pipeline triggered successfully. Task ID: {task_id}",
        "tenant_id": ingest_request.tenant_id,
        "agent_id": agent_id,
        "status": StatusEnum(stored_ingestion_data["status"]),
        "progress": stored_ingestion_data["progress"],
        "created_at": stored_ingestion_data["created_at"],
        "created_by": created_by_dict,  # Pass as dict, let Pydantic reconstruct
        "stages": stages_schema,
        "vector_db": stored_ingestion_data.get("vector_db"),
        "error": stored_ingestion_data.get("error")
    }
    
    return IngestResponse(**response_data)


@router.get("/ingest/{ingest_id}", response_model=IngestStatusResponse)
async def get_ingestion_status(ingest_id: str):
    """Get ingestion status by ID"""
    try:
        ingestion_data = await get_ingestion_by_id(ingest_id)
        source_data = await get_data_source_by_id(ingestion_data["source_id"])
        
        # Convert stages dict to StagesSchema
        stages_dict = ingestion_data["stages"]
        stages_schema = StagesSchema(
            data_extraction=StageSchema(**stages_dict["data_extraction"]),
            chunking=StageSchema(**stages_dict["chunking"]),
            embedding=StageSchema(**stages_dict["embedding"]),
            vector_store=StageSchema(**stages_dict["vector_store"]),
        )
        
        return IngestStatusResponse(
            ingest_id=ingestion_data["ingest_id"],
            source=source_data,
            tenant_id=ingestion_data["tenant_id"],
            agent_id=ingestion_data.get("agent_id"),
            status=StatusEnum(ingestion_data["status"]),
            progress=ingestion_data["progress"],
            stages=stages_schema,
            created_at=ingestion_data["created_at"],
            updated_at=ingestion_data["updated_at"],
            vector_db=ingestion_data.get("vector_db"),
            error=ingestion_data.get("error")
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving ingestion: {str(e)}")


@router.get("/ingest", response_model=List[IngestStatusResponse])
async def list_ingestions(
    tenant_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    status: Optional[str] = None,
    page: Optional[int] = None,
    size: Optional[int] = None
):
    """List all ingestion jobs, optionally filtered by tenant_id, agent_id, and status. Paginates if page and size are provided."""
    try:
        ingestion_list = await get_all_ingestions(tenant_id=tenant_id, agent_id=agent_id, status=status, page=page, size=size)
        ingestions = []

        for ingestion_data in ingestion_list:
            try:
                source_data = await get_data_source_by_id(ingestion_data["source_id"])

                stages_dict = ingestion_data["stages"]
                stages_schema = StagesSchema(
                    data_extraction=StageSchema(**stages_dict["data_extraction"]),
                    chunking=StageSchema(**stages_dict["chunking"]),
                    embedding=StageSchema(**stages_dict["embedding"]),
                    vector_store=StageSchema(**stages_dict["vector_store"]),
                )

                ingestions.append(IngestStatusResponse(
                    ingest_id=ingestion_data["ingest_id"],
                    source=source_data,
                    tenant_id=ingestion_data["tenant_id"],
                    agent_id=ingestion_data.get("agent_id"),
                    status=StatusEnum(ingestion_data["status"]),
                    progress=ingestion_data["progress"],
                    stages=stages_schema,
                    created_at=ingestion_data["created_at"],
                    updated_at=ingestion_data["updated_at"],
                    vector_db=ingestion_data.get("vector_db"),
                    error=ingestion_data.get("error")
                ))
            except Exception as e:
                logger.error(f"Error processing ingestion {ingestion_data.get('ingest_id')}: {str(e)}")
                continue

        return ingestions
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving ingestions: {str(e)}")


@router.put("/ingest/{ingest_id}/cancel", status_code=200)
async def cancel_ingestion(ingest_id: str):
    """Cancel an ingestion job - stops the process and updates status to cancelled"""
    try:
        ingestion_data = await get_ingestion_by_id(ingest_id)
        
        if ingestion_data["status"] in ["completed", "failed", "cancelled"]:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot cancel ingestion with status: {ingestion_data['status']}"
            )
        
        # Update status to cancelled - this stops any ongoing processing
        from app.utils.db.ingestion import update_ingestion_status
        await update_ingestion_status(ingest_id, status=StatusEnum.cancelled.value)
        
        # Get updated ingestion data
        updated_ingestion = await get_ingestion_by_id(ingest_id)
        source_data = await get_data_source_by_id(updated_ingestion["source_id"])
        
        # Convert stages dict to StagesSchema
        stages_dict = updated_ingestion["stages"]
        stages_schema = StagesSchema(
            data_extraction=StageSchema(**stages_dict["data_extraction"]),
            chunking=StageSchema(**stages_dict["chunking"]),
            embedding=StageSchema(**stages_dict["embedding"]),
            vector_store=StageSchema(**stages_dict["vector_store"]),
        )
        
        return IngestStatusResponse(
            ingest_id=updated_ingestion["ingest_id"],
            source=source_data,
            tenant_id=updated_ingestion["tenant_id"],
            agent_id=updated_ingestion.get("agent_id"),
            status=StatusEnum(updated_ingestion["status"]),
            progress=updated_ingestion["progress"],
            stages=stages_schema,
            created_at=updated_ingestion["created_at"],
            updated_at=updated_ingestion["updated_at"],
            vector_db=updated_ingestion.get("vector_db"),
            error=updated_ingestion.get("error")
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error cancelling ingestion: {str(e)}")


@router.get("/ingest/task/{task_id}", status_code=200)
async def get_task_status(task_id: str):
    """
    Get the status of a Celery task by task_id.
    
    Returns task status information including:
    - task_id: The Celery task ID
    - status: Task status (PENDING, STARTED, SUCCESS, FAILURE, RETRY, REVOKED)
    - result: Task result if completed
    - error: Error message if task failed
    - message: Human-readable status message
    """
    try:
        task_status = CeleryTaskManager.get_task_status(task_id)
        return task_status
    except Exception as e:
        logger.error(f"Error retrieving task status for {task_id}: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving task status: {str(e)}"
        )


@router.delete("/ingest/{ingest_id}", status_code=204)
async def delete_ingestion(
    ingest_id: str,
    vector_store=Depends(get_vector_store),
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    """Delete an ingestion job - removes from database, deletes associated documents from vector store, and deletes source file from S3"""
    try:
        def _is_bucket_url(url: Optional[str]) -> bool:
            if not url:
                return False
            return url.startswith("https://") and (
                "s3" in url.lower() or "amazonaws.com" in url.lower()
            )

        ingestion_data = await get_ingestion_by_id(ingest_id)
        source_id = ingestion_data["source_id"]
        agent_id = ingestion_data.get("agent_id")
        
        # Get source data to retrieve source_url
        try:
            source_data = await get_data_source_by_id(source_id)
            source_url = source_data.source_url
            media_urls = source_data.media_urls
            
            # Delete source file from S3 if it's an S3 URL
            if _is_bucket_url(source_url):
                try:
                    await Storage.Aws.delete(s3_url=source_url)
                    logger.info(f"Deleted source file from S3: {source_url}")
                except Exception as e:
                    logger.warning(f"Failed to delete source file from S3: {str(e)}. Continuing with other deletions.")

            # Delete media files from S3 if any
            if media_urls:
                for media_url in media_urls:
                    if not _is_bucket_url(media_url):
                        continue
                    try:
                        await Storage.Aws.delete(s3_url=media_url)
                        logger.info(f"Deleted media file from S3: {media_url}")
                    except Exception as e:
                        logger.warning(f"Failed to delete media file from S3: {str(e)}. Continuing with other deletions.")
        except HTTPException as e:
            if e.status_code != 404:
                logger.warning(f"Failed to retrieve source data for deletion: {str(e)}")
        except Exception as e:
            logger.warning(f"Error retrieving source data: {str(e)}. Continuing with other deletions.")

        # Delete ingestion from database before data source to avoid FK cascade
        # (ingestions.source_id has ON DELETE CASCADE referencing data_sources)
        await delete_ingestion_from_db(ingest_id)

        # Delete data source from database
        try:
            await delete_data_source(source_id)
            logger.info(f"Deleted data source {source_id} from database")
        except HTTPException as e:
            if e.status_code != 404:
                logger.warning(f"Failed to delete data source {source_id}: {str(e)}")
        except Exception as e:
            logger.warning(f"Error deleting data source {source_id}: {str(e)}. Continuing.")

        # Get collection_name from vector_db or use default pattern
        collection_name = None
        vector_db = ingestion_data.get("vector_db")
        if vector_db:
            if isinstance(vector_db, VectorDBSchema):
                collection_name = vector_db.collection_name
            elif isinstance(vector_db, dict):
                collection_name = vector_db.get("collection_name")
            elif hasattr(vector_db, "collection_name"):
                # If it's a Pydantic model or similar object
                collection_name = vector_db.collection_name

        # If no collection_name from vector_db, use default pattern
        if not collection_name:
            collection_name = f"{ingestion_data['tenant_id']}_{ingestion_data['agent_id']}"

        # Delete documents from Chroma vector store where source_id matches
        try:
            deleted_count = await vector_store.delete_by_metadata(
                collection_name=collection_name,
                metadata_filter={"source_id": source_id}
            )
            logger.info(f"Deleted {deleted_count} documents from Chroma collection '{collection_name}' with source_id: {source_id}")
        except Exception as e:
            logger.warning(f"Failed to delete documents from vector store: {str(e)}. Continuing with DB deletion.")

        if agent_id:
            await decrement_document_ingestions_count(agent_id)

        # Regenerate starter questions in background after ingestion is deleted
        if agent_id:
            background_tasks.add_task(
                regenerate_starter_questions_background,
                agent_id=agent_id,
                trigger="remove"
            )
        
        return None
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting ingestion: {str(e)}")


@router.post("/cleanup", status_code=200)
async def cleanup_data(
    vector_store=Depends(get_vector_store),
    current_user: dict = Depends(get_current_user)
):
    """
    Cleanup orphaned data from database and vector store.
    
    Performs the following cleanup operations:
    1. Delete data sources that have no associated ingestions
    2. Delete ingestions with invalid agent_id or tenant_id
    3. Delete collections from vector store with invalid tenant_id or agent_id
    4. Delete documents from collections with invalid source_id or no ingestion
    """
    cleanup_summary = {
        "orphaned_data_sources_deleted": 0,
        "invalid_ingestions_deleted": 0,
        "invalid_collections_deleted": 0,
        "orphaned_documents_deleted": 0,
        "errors": []
    }
    
    try:
        def _is_bucket_url(url: Optional[str]) -> bool:
            if not url:
                return False
            return url.startswith("https://") and (
                "s3" in url.lower() or "amazonaws.com" in url.lower()
            )

        # ========== 1. DELETE ORPHANED DATA SOURCES ==========
        logger.info("Starting cleanup: Deleting orphaned data sources...")
        try:
            # Get all ingestions to find which source_ids are still referenced
            all_ingestions = await get_all_ingestions()
            referenced_source_ids = {ing.get("source_id") for ing in all_ingestions if ing.get("source_id")}
            
            # Get all data sources
            all_data_sources = await get_all_data_sources()
            
            # Find orphaned sources (sources with no ingestions)
            for source in all_data_sources:
                if source.source_id not in referenced_source_ids:
                    try:
                        if _is_bucket_url(source.source_url):
                            try:
                                await Storage.Aws.delete(s3_url=source.source_url)
                                logger.info(f"Deleted source file from S3: {source.source_url}")
                            except Exception as e:
                                logger.warning(
                                    f"Failed to delete source file from S3: {str(e)}. Continuing with deletion."
                                )

                        if source.media_urls:
                            for media_url in source.media_urls:
                                if not _is_bucket_url(media_url):
                                    continue
                                try:
                                    await Storage.Aws.delete(s3_url=media_url)
                                    logger.info(f"Deleted media file from S3: {media_url}")
                                except Exception as e:
                                    logger.warning(
                                        f"Failed to delete media file from S3: {str(e)}. Continuing with deletion."
                                    )

                        await delete_data_source(source.source_id)
                        cleanup_summary["orphaned_data_sources_deleted"] += 1
                        logger.info(f"Deleted orphaned data source: {source.source_id}")
                    except Exception as e:
                        error_msg = f"Error deleting orphaned data source {source.source_id}: {str(e)}"
                        logger.warning(error_msg)
                        cleanup_summary["errors"].append(error_msg)
        except Exception as e:
            error_msg = f"Error during orphaned data sources cleanup: {str(e)}"
            logger.error(error_msg, exc_info=True)
            cleanup_summary["errors"].append(error_msg)
        
        # ========== 2. DELETE INVALID INGESTIONS ==========
        logger.info("Starting cleanup: Deleting invalid ingestions...")
        try:
            all_ingestions = await get_all_ingestions()
            for ingestion in all_ingestions:
                ingest_id = ingestion.get("ingest_id")
                agent_id = ingestion.get("agent_id")
                tenant_id = ingestion.get("tenant_id")
                
                # Check if agent_id or tenant_id are invalid
                agent_valid = await check_agent_exists(agent_id) if agent_id else False
                tenant_valid = await check_tenant_exists(tenant_id) if tenant_id else False
                
                if not agent_valid or not tenant_valid:
                    try:
                        await delete_ingestion_from_db(ingest_id)
                        cleanup_summary["invalid_ingestions_deleted"] += 1
                        logger.info(f"Deleted invalid ingestion: {ingest_id} (agent_valid={agent_valid}, tenant_valid={tenant_valid})")
                    except Exception as e:
                        error_msg = f"Error deleting invalid ingestion {ingest_id}: {str(e)}"
                        logger.warning(error_msg)
                        cleanup_summary["errors"].append(error_msg)
        except Exception as e:
            error_msg = f"Error during invalid ingestions cleanup: {str(e)}"
            logger.error(error_msg, exc_info=True)
            cleanup_summary["errors"].append(error_msg)
        
        # ========== 3. DELETE INVALID COLLECTIONS ==========
        logger.info("Starting cleanup: Deleting invalid collections from vector store...")
        try:
            if vector_store:
                # Get all collections from vector store
                collection_names = vector_store.list_collections()
                
                for collection_name in collection_names:
                    try:
                        # Extract tenant_id and agent_id from collection name
                        # Collection name format is typically: "{tenant_id}_{agent_id}"
                        parts = collection_name.split("_", 1)
                        if len(parts) >= 2:
                            tenant_id = parts[0]
                            agent_id = parts[1]
                        else:
                            # If format doesn't match, try to get from collection metadata
                            # Get a sample document to extract metadata
                            docs = vector_store.get_all_documents(collection_name)
                            if docs.get("metadatas") and len(docs["metadatas"]) > 0:
                                sample_meta = docs["metadatas"][0]
                                tenant_id = sample_meta.get("tenant_id")
                                agent_id = sample_meta.get("agent_id")
                            else:
                                # Can't determine tenant/agent, skip
                                logger.warning(f"Could not determine tenant_id/agent_id for collection {collection_name}, skipping")
                                continue
                        
                        # Check if tenant_id and agent_id exist
                        tenant_valid = await check_tenant_exists(tenant_id) if tenant_id else False
                        agent_valid = await check_agent_exists(agent_id) if agent_id else False
                        
                        if not tenant_valid or not agent_valid:
                            # Delete the collection
                            if vector_store.delete_collection(collection_name):
                                cleanup_summary["invalid_collections_deleted"] += 1
                                logger.info(f"Deleted invalid collection: {collection_name} (tenant_valid={tenant_valid}, agent_valid={agent_valid})")
                            else:
                                error_msg = f"Failed to delete collection {collection_name}"
                                logger.warning(error_msg)
                                cleanup_summary["errors"].append(error_msg)
                    except Exception as e:
                        error_msg = f"Error processing collection {collection_name}: {str(e)}"
                        logger.warning(error_msg, exc_info=True)
                        cleanup_summary["errors"].append(error_msg)
            else:
                logger.warning("Vector store not available, skipping collection cleanup")
        except Exception as e:
            error_msg = f"Error during invalid collections cleanup: {str(e)}"
            logger.error(error_msg, exc_info=True)
            cleanup_summary["errors"].append(error_msg)
        
        # ========== 4. DELETE ORPHANED DOCUMENTS ==========
        logger.info("Starting cleanup: Deleting orphaned documents from collections...")
        try:
            if vector_store:
                collection_names = vector_store.list_collections()
                
                for collection_name in collection_names:
                    try:
                        # Get all documents from the collection
                        docs = vector_store.get_all_documents(collection_name)
                        ids = docs.get("ids", [])
                        metadatas = docs.get("metadatas", [])
                        
                        if not ids:
                            continue
                        
                        # Find orphaned document IDs
                        orphaned_ids = []
                        for idx, metadata in enumerate(metadatas):
                            if not metadata:
                                continue
                            
                            source_id = metadata.get("source_id")
                            
                            # Check if source exists and has ingestion
                            if source_id:
                                source_exists = await check_source_exists(source_id)
                                ingestion_exists = await check_ingestion_exists_for_source(source_id)
                                
                                if not source_exists or not ingestion_exists:
                                    orphaned_ids.append(ids[idx])
                            else:
                                # No source_id in metadata, consider it orphaned
                                orphaned_ids.append(ids[idx])
                        
                        # Delete orphaned documents
                        if orphaned_ids:
                            deleted_count = vector_store.delete_documents_by_ids(collection_name, orphaned_ids)
                            cleanup_summary["orphaned_documents_deleted"] += deleted_count
                            logger.info(f"Deleted {deleted_count} orphaned documents from collection {collection_name}")
                    except Exception as e:
                        error_msg = f"Error processing documents in collection {collection_name}: {str(e)}"
                        logger.warning(error_msg, exc_info=True)
                        cleanup_summary["errors"].append(error_msg)
            else:
                logger.warning("Vector store not available, skipping document cleanup")
        except Exception as e:
            error_msg = f"Error during orphaned documents cleanup: {str(e)}"
            logger.error(error_msg, exc_info=True)
            cleanup_summary["errors"].append(error_msg)
        
        logger.info(f"Cleanup completed. Summary: {cleanup_summary}")
        return cleanup_summary
        
    except Exception as e:
        logger.error(f"Critical error during cleanup: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error during cleanup: {str(e)}")


@router.post("/bulk-ingest-urls", response_model=BulkIngestionResponse, status_code=202)
async def bulk_ingest_urls(
    request: BulkIngestionRequest,
    background_tasks: BackgroundTasks = BackgroundTasks(),
    current_user: dict = Depends(get_current_user),
):
    """
    Ingest a list of web URLs one by one into an agent.

    For each URL, builds an IngestRequest payload and calls the trigger_ingestion
    pipeline (data extraction → chunking → embedding → vector store).

    Returns a summary of queued and failed URLs.
    """
    results: list[BulkIngestUrlItemResult] = []
    queued = 0
    failed = 0

    # Resolve tenant_id: use request value if provided, else fall back to auth token
    tenant_id = request.tenant_id or current_user.get("tenant_id")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="tenant_id is required. Provide it in the request or ensure your auth token includes it.")

    for url in request.urls:
        try:
            # Build the ingest payload for this URL
            payload = {
                "source": {
                    "source_url": url,
                    "source_type": SourceType.web_url.value,
                    "agent_id": request.agent_id,
                    "tenant_id": tenant_id,
                },
                "agent_id": request.agent_id,
                "tenant_id": tenant_id,
            }

            if request.embedding_provider:
                payload["embedding_provider"] = {
                    "provider": request.embedding_provider.provider.value if request.embedding_provider.provider else None,
                    "model": request.embedding_provider.model.value if request.embedding_provider.model else None,
                }

            if request.llm_provider:
                payload["llm_provider"] = request.llm_provider.value

            ingest_response = await trigger_ingestion(
                ingest_request=json.dumps(payload),
                file=None,
                background_tasks=background_tasks,
                current_user=current_user,
            )

            results.append(BulkIngestUrlItemResult(
                url=url,
                ingest_id=ingest_response.ingest_id,
                status="queued",
            ))
            queued += 1
            logger.info(f"[BULK INGEST] Queued: {url} → ingest_id={ingest_response.ingest_id}")

        except Exception as e:
            results.append(BulkIngestUrlItemResult(
                url=url,
                status="failed",
                error=str(e),
            ))
            failed += 1
            logger.error(f"[BULK INGEST] Failed: {url} → {e}")

    return BulkIngestionResponse(
        agent_id=request.agent_id,
        tenant_id=tenant_id,
        total=len(request.urls),
        queued=queued,
        failed=failed,
        results=results,
    )
