from datetime import datetime
from typing import List, Optional
import uuid
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from schemas.upload import UploadResponse, SourceType

router = APIRouter(prefix="/data", tags=["upload"])

# In-memory storage (replace with actual database in production)
uploads_db = {}

def parse_source_type(source_type_str: str) -> SourceType:
    try:
        return SourceType(source_type_str)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid source_type '{source_type_str}'. Allowed types: {', '.join([st.value for st in SourceType])}"
        )

@router.post("/upload", response_model=UploadResponse, status_code=201)
async def upload_document(
    file: Optional[UploadFile] = File(None),
    source_url: Optional[str] = Form(None),
    source_type: str = Form(...),
    tenant_id: str = Form(...),
    # Note: storage_type and bucket_name not in UploadResponse schema and are ignored here
):
    """
    Upload a document or source URL for ingestion.
    Either provide a file upload OR a source_url, not both.
    """
    if not file and not source_url:
        raise HTTPException(
            status_code=400,
            detail="Either file or source_url must be provided"
        )
    if file and source_url:
        raise HTTPException(
            status_code=400,
            detail="Provide either file or source_url, not both"
        )
    # Parse the source_type against the enum
    parsed_source_type = parse_source_type(source_type)

    upload_id = str(uuid.uuid4())

    # In production, save file to storage backend
    if file:
        # Validate file type
        allowed_types = ["pdf", "docx", "txt", "csv", "html", "md", "mp3", "wav", "m4a", "flac", "aac", "ogg", "wma", "jpg", "jpeg", "png", "gif", "bmp", "tif", "tiff", "svg"]
        file_ext = file.filename.split(".")[-1].lower() if file.filename else ""
        if file_ext not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail=f"File type {file_ext} not allowed. Allowed types: {', '.join(allowed_types)}"
            )
        # Read file content (in production, save to storage)
        file_content = await file.read()
        # Here you would save to S3, local storage, etc.

    # Use datetime object for created_at as required by UploadResponse schema
    created_at = datetime.now(datetime.timezone.utc)

    upload_data = {
        "upload_id": upload_id,
        "source_url": source_url,
        "source_type": parsed_source_type,
        "tenant_id": tenant_id,
        "status": "pending",
        "created_at": created_at,
        "created_by": None,  # Placeholder for created_by UserResponse
        "message": "Upload successful. Ingestion pipeline triggered."
    }
    uploads_db[upload_id] = upload_data

    # In production, trigger the next step in ingestion flow (data-extraction)
    # await trigger_data_extraction(upload_id)

    return UploadResponse(**upload_data)

@router.get("/upload/{upload_id}", response_model=UploadResponse)
async def get_upload_status(upload_id: str):
    """Get upload status by ID"""
    if upload_id not in uploads_db:
        raise HTTPException(status_code=404, detail="Upload not found")
    upload_data = uploads_db[upload_id]
    # Ensure required fields are present for UploadResponse
    return UploadResponse(**upload_data)

@router.get("/upload", response_model=List[UploadResponse])
async def list_uploads(
    tenant_id: Optional[str] = None
):
    """List all uploads, optionally filtered by tenant_id"""
    uploads = []
    for upload_data in uploads_db.values():
        if tenant_id and upload_data["tenant_id"] != tenant_id:
            continue
        uploads.append(UploadResponse(**upload_data))
    return uploads
