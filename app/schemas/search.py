from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from app.schemas.common import LLMRoutingFlag
from schemas.agent import EmbeddingProvider, LLMProvider


class ChatMessage(BaseModel):
    role: str
    content: str


class SearchRequest(BaseModel):
    query: str
    agent_id: str
    tenant_id: str
    top_k: Optional[int] = 5
    filters: Optional[Dict[str, Any]] = None
    chat_history: Optional[List[ChatMessage]] = None
    deployment_slug: Optional[str] = None
    llm_provider: Optional[LLMProvider] = None
    embedding_provider: Optional[EmbeddingProvider] = Field(None, description="Embedding provider configuration for this search")
    llm_routing: Optional[LLMRoutingFlag] = Field(None, description="Enable LLM routing flag (true/false).")
    system_prompt: Optional[str] = Field(None, description="System prompt to guide the search process.")
    summary_prompt: bool = Field(True, description="Include summary section in the answer. Set to false to omit.")
    followup_questions: bool = Field(True, description="Include follow-up questions in the answer. Set to false to omit.")

class SearchResult(BaseModel):
    document_id: str
    document_text: str
    score: float
    metadata: Optional[Dict[str, Any]] = None


class SearchResponse(BaseModel):
    search_id: str
    query: str
    agent_id: str
    tenant_id: str
    results: List[SearchResult]
    answer: Optional[str] = None
    follow_up_questions: Optional[List[str]] = None
    total_results: int
    search_time_ms: Optional[float] = None
    created_at: str


class SearchHistoryResponse(BaseModel):
    search_id: str
    query: str
    agent_id: str
    tenant_id: str
    total_results: int
    created_at: str

