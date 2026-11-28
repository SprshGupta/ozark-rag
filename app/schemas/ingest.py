from enum import Enum
from typing import Optional, Any, Dict, Literal, List
from pydantic import BaseModel, Field
from datetime import datetime
from app.schemas.common import EmbeddingProvider, LLMProviderName
from schemas.user import UserResponse
from schemas.tenant import DBCategory, DBEngine


class DocumentType(str, Enum):
    # Text documents
    pdf = "pdf"
    doc = "doc"
    docx = "docx"
    txt = "txt"
    csv = "csv"
    xls = "xls"
    xlsx = "xlsx"
    ppt = "ppt"
    pptx = "pptx"
    html = "html"
    md = "md"
    rtf = "rtf"
    odt = "odt"
    ods = "ods"
    odp = "odp"
    json = "json"
    xml = "xml"
    epub = "epub"
    mobi = "mobi"
    tsv = "tsv"
    # Images
    jpg = "jpg"
    jpeg = "jpeg"
    png = "png"
    gif = "gif"
    bmp = "bmp"
    tif = "tif"
    tiff = "tiff"
    svg = "svg"
    webp = "webp"
    # Audio files
    mp3 = "mp3"
    wav = "wav"
    m4a = "m4a"
    flac = "flac"
    aac = "aac"
    ogg = "ogg"
    wma = "wma"
    aiff = "aiff"
    # Video files
    mp4 = "mp4"
    avi = "avi"
    mov = "mov"
    mkv = "mkv"
    flv = "flv"
    wmv = "wmv"
    webm = "webm"
    m4v = "m4v"
    gp3 = "3gp"  # 3gp format, named gp3 to avoid starting with number
    ogv = "ogv"



class SourceType(str, Enum):
    web_url = "web_url"
    document = "document"
    database = "Database"
    api = "API"
    cloud_storage_url = "cloud_storage_url"


class StatusEnum(str, Enum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = 'failed'
    cancelled = "cancelled"


class StageSchema(BaseModel):
    status: StatusEnum = Field(..., description="Stage status: processing or completed or failed")
    started_at: Optional[str] = Field(None, description="Stage started timestamp (ISO format)")
    completed_at: Optional[str] = Field(None, description="Stage completed timestamp (ISO format)")
    error: Optional[str] = Field(None, description="Error message if any")


class StagesSchema(BaseModel):
    data_extraction: StageSchema
    chunking: StageSchema
    embedding: StageSchema
    vector_store: StageSchema

class VectorDBSchema(BaseModel):
    name: str = Field(..., description="Name of the vector database")
    category: DBCategory = Field(..., description="Category of the vector database")  # from tenant.py
    engine: DBEngine = Field(..., description="Engine of the vector database")        # from tenant.py
    collection_name: str = Field(..., description="Name of the collection/table in the vector database")


class DataSourceStatus(str, Enum):
    active = "active"
    inactive = "inactive"

class DataSource(BaseModel):
    source_id: Optional[str] = None  # Will be auto-generated if not provided
    source_url: Optional[str] = None
    source_type: Optional[SourceType] = None  # Will be auto-determined if not provided
    document_type: Optional[DocumentType] = None
    tenant_id: Optional[str] = None  # Will be auto-filled from auth token
    agent_id: Optional[str] = None  # Will be auto-filled from request or auth
    status: Optional[DataSourceStatus] = DataSourceStatus.active  # Default status with enum
    created_at: Optional[datetime] = None  # Will be auto-filled with current time
    created_by: Optional[UserResponse] = None  # Will be auto-filled from auth token
    media_urls: Optional[List[str]] = None


class IngestRequest(BaseModel):
    source: DataSource
    tenant_id: Optional[str] = None  # Will be auto-filled from auth token
    agent_id: Optional[str] = None  # Will be auto-filled from source.agent_id or validated
    created_at: Optional[datetime] = None  # Will be auto-filled with current time
    created_by: Optional[UserResponse] = None  # Will be auto-filled from auth token
    vector_db: Optional[VectorDBSchema] = Field(None, description="Vector database configuration for this ingestion")
    embedding_provider: Optional[EmbeddingProvider] = Field(None, description="Embedding provider configuration for this ingestion")
    llm_provider: Optional[LLMProviderName] = Field(None, description="LLM provider for data extraction")


class IngestResponse(BaseModel):
    ingest_id: str
    source: DataSource
    message: str
    tenant_id: str
    agent_id: Optional[str] = None
    status: StatusEnum
    progress: int = 0
    created_at: str
    created_by: Optional[UserResponse] = None
    stages: StagesSchema
    vector_db: Optional[VectorDBSchema] = Field(None, description="Vector database configuration for this ingestion")
    error: Optional[str] = Field(None, description="Error message at the ingestion level, if any")


class IngestStatusResponse(BaseModel):
    ingest_id: str
    source: DataSource
    tenant_id: str
    agent_id: Optional[str] = None
    status: StatusEnum
    progress: int = 0
    stages: StagesSchema
    created_at: str
    updated_at: str
    vector_db: Optional[VectorDBSchema] = Field(None, description="Vector database configuration for this ingestion")
    error: Optional[str] = Field(None, description="Error message at the ingestion level, if any")


# ── Bulk URL Ingestion ────────────────────────────────────────────────────────

class BulkIngestionRequest(BaseModel):
    urls: List[str] = Field(..., min_length=1, description="List of web URLs to ingest")
    agent_id: str = Field(..., description="Agent ID to ingest all URLs into")
    tenant_id: Optional[str] = Field(None, description="Tenant ID (auto-filled from auth token if omitted)")
    embedding_provider: Optional[EmbeddingProvider] = Field(None, description="Embedding provider to use for all URLs")
    llm_provider: Optional[LLMProviderName] = Field(None, description="LLM provider for data extraction")


class BulkIngestUrlItemResult(BaseModel):
    url: str = Field(..., description="The URL that was submitted for ingestion")
    ingest_id: Optional[str] = Field(None, description="Ingestion job ID if successfully queued")
    status: str = Field(..., description="'queued' if dispatched successfully, 'failed' if an error occurred")
    error: Optional[str] = Field(None, description="Error message if this URL failed to queue")


class BulkIngestionResponse(BaseModel):
    agent_id: str = Field(..., description="Agent ID all URLs were ingested into")
    tenant_id: str = Field(..., description="Tenant ID")
    total: int = Field(..., description="Total number of URLs submitted")
    queued: int = Field(..., description="Number of URLs successfully queued for ingestion")
    failed: int = Field(..., description="Number of URLs that failed to queue")
    results: List[BulkIngestUrlItemResult] = Field(..., description="Per-URL result details")

