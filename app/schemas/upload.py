from enum import Enum
from typing import Optional
from datetime import datetime
from pydantic import BaseModel
from schemas.user import UserResponse  # Import the user schema for created_by


class SourceType(str, Enum):
    web_url = "web_url"
    document = "document"
    database = "Database"
    api = "API"
    cloud_storage_url = "cloud_storage_url"


class UploadResponse(BaseModel):
    upload_id: str
    message: str
    source_url: Optional[str] = None
    source_type: SourceType
    tenant_id: str
    status: str
    created_at: datetime
    created_by: Optional[UserResponse] = None


class UploadMetadata(BaseModel):
    tenant_id: str
    source_type: SourceType
    source_url: Optional[str] = None
    created_by: Optional[UserResponse] = None
    created_at: Optional[datetime] = None
