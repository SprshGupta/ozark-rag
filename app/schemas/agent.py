from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field
from app.schemas.common import EmbeddingProvider, LLMRoutingFlag
from schemas.ingest import VectorDBSchema
from app.schemas.common import LLMProviderName,LLMModelName


class Prompts(BaseModel):
    system_prompt: Optional[str] = Field(None, description="System prompt for the agent")


class Deployment(BaseModel):
    deployment_id: Optional[str] = Field(None, description="Unique identifier for the deployment")
    slug: Optional[str] = Field(None, description="URL slug for the deployment")


class LLMProvider(BaseModel):
    provider: Optional[LLMProviderName] = Field(None, description="LLM provider for the agent")
    model: Optional[LLMModelName] = Field(None, description="Model for the LLM provider")
    api_key: Optional[str] = Field(None, description="API key for the LLM provider")
    base_url: Optional[str] = Field(None, description="Base URL for the LLM provider")


class AgentCreate(BaseModel):
    tenant_id: str
    name: str
    domain: Optional[str] = None
    category: Optional[str] = None
    document_ingestions_count: Optional[int] = 0
    description: Optional[str] = None
    type: Optional[str] = None
    status: Optional[str] = None
    owner_user_id: Optional[str] = None
    owner: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    last_run: Optional[datetime] = None
    success_rate: Optional[float] = 0
    latency: Optional[float] = 0
    total_requests: Optional[int] = 0
    average_cost_per_request: Optional[float] = 0.0
    average_time_to_first_token_per_request: Optional[float] = 0.0
    average_latency: Optional[float] = 0.0
    tags: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None
    logo_url: Optional[str] = None
    deployment: Optional[Deployment] = None
    document_ids: Optional[List[str]] = None
    starter_questions: Optional[List[str]] = None
    vector_db: Optional[VectorDBSchema] = Field(None, description="Vector database configuration for this agent")
    prompts: Optional[Prompts] = None
    llm_provider: Optional[LLMProvider] = None
    embedding_provider: Optional[EmbeddingProvider] = None
    llm_routing: Optional[LLMRoutingFlag] = Field(None, description="Enable LLM routing flag (true/false).")
    

class AgentUpdate(BaseModel):
    name: Optional[str] = None
    domain: Optional[str] = None
    category: Optional[str] = None
    document_ingestions_count: Optional[int] = None
    description: Optional[str] = None
    type: Optional[str] = None
    status: Optional[str] = None
    owner_user_id: Optional[str] = None
    owner: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    last_run: Optional[datetime] = None
    success_rate: Optional[float] = None
    latency: Optional[float] = None
    total_requests: Optional[int] = None
    average_cost_per_request: Optional[float] = None
    average_time_to_first_token_per_request: Optional[float] = None
    average_latency: Optional[float] = None
    tags: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None
    logo_url: Optional[str] = None
    deployment: Optional[Deployment] = None
    document_ids: Optional[List[str]] = None
    starter_questions: Optional[List[str]] = None
    vector_db: Optional[VectorDBSchema] = Field(None, description="Vector database configuration for this agent")
    prompts: Optional[Prompts] = None
    llm_provider: Optional[LLMProvider] = None
    embedding_provider: Optional[EmbeddingProvider] = None
    llm_routing: Optional[LLMRoutingFlag] = Field(None, description="Enable LLM routing flag (true/false).")


class AgentResponse(BaseModel):
    id: str
    tenant_id: str
    name: str
    domain: Optional[str] = None
    category: Optional[str] = None
    document_ingestions_count: int = 0
    description: Optional[str] = None
    type: Optional[str] = None
    status: Optional[str] = None
    owner_user_id: Optional[str] = None
    owner: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    last_run: Optional[datetime] = None
    success_rate: Optional[float] = 0
    latency: Optional[float] = 0
    total_requests: Optional[int] = 0
    average_cost_per_request: Optional[float] = 0.0
    average_time_to_first_token_per_request: Optional[float] = 0.0
    average_latency: Optional[float] = 0.0
    tags: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None
    logo_url: Optional[str] = None
    deployment: Optional[Deployment] = None
    document_ids: Optional[List[str]] = None
    starter_questions: Optional[List[str]] = None
    vector_db: Optional[VectorDBSchema] = Field(None, description="Vector database configuration for this agent")
    prompts: Optional[Prompts] = None
    llm_provider: Optional[LLMProvider] = None
    embedding_provider: Optional[EmbeddingProvider] = None
    llm_routing: Optional[LLMRoutingFlag] = Field(None, description="Enable LLM routing flag (true/false).")

