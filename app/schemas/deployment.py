from typing import List, Optional
from datetime import datetime
from pydantic import BaseModel, Field
from schemas.agent import AgentResponse


class DeploymentCreate(BaseModel):
    agent_id: str = Field(..., description="ID of the agent this deployment belongs to")
    tenant_id: Optional[str] = Field(None, description="ID of the tenant (auto-filled from agent or auth token if not provided)")
    name: str = Field(..., description="Name of the deployment")
    slug: Optional[str] = Field(None, description="URL slug for the deployment (auto-generated from name if not provided)")
    description: Optional[str] = Field("", description="Description of the deployment")
    status: Optional[str] = Field("active", description="Status of the deployment")
    url: Optional[str] = Field(None, description="URL path for the deployment")
    is_public: Optional[bool] = Field(True, description="Whether the deployment is public")
    require_auth: Optional[bool] = Field(False, description="Whether authentication is required")
    allowed_users: Optional[List[str]] = Field(default_factory=list, description="List of allowed user IDs")
    allowed_organizations: Optional[List[str]] = Field(default_factory=list, description="List of allowed organization IDs")
    access_token: Optional[str] = Field(None, description="Access token for the deployment")


class DeploymentUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    status: Optional[str] = None
    url: Optional[str] = None
    slug: Optional[str] = None
    is_public: Optional[bool] = None
    require_auth: Optional[bool] = None
    allowed_users: Optional[List[str]] = None
    allowed_organizations: Optional[List[str]] = None
    access_token: Optional[str] = None


class DeploymentResponse(BaseModel):
    deployment_id: str = Field(..., description="Unique identifier for the deployment")
    agent_id: str = Field(..., description="ID of the agent this deployment belongs to")
    tenant_id: str = Field(..., description="ID of the tenant this deployment belongs to")
    name: str = Field(..., description="Name of the deployment")
    description: str = Field("", description="Description of the deployment")
    status: str = Field(..., description="Status of the deployment")
    url: str = Field(..., description="URL path for the deployment")
    slug: str = Field(..., description="URL slug for the deployment")
    created_at: datetime = Field(..., description="Timestamp when the deployment was created")
    is_public: bool = Field(..., description="Whether the deployment is public")
    require_auth: bool = Field(..., description="Whether authentication is required")
    allowed_users: List[str] = Field(default_factory=list, description="List of allowed user IDs")
    allowed_organizations: List[str] = Field(default_factory=list, description="List of allowed organization IDs")
    access_token: Optional[str] = Field(None, description="Access token for the deployment")
    agent: Optional[AgentResponse] = Field(None, description="Agent object associated with this deployment")

