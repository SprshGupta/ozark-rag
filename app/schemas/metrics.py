from pydantic import BaseModel, Field
from typing import List, Optional


class TokenUsage(BaseModel):
    """Token usage information"""
    input_tokens: int = Field(..., description="Number of input/prompt tokens")
    output_tokens: int = Field(..., description="Number of output/completion tokens")
    total_tokens: int = Field(..., description="Total tokens used")


class CostBreakdown(BaseModel):
    """Cost breakdown in USD"""
    input_cost: float = Field(..., description="Cost for input tokens in USD")
    output_cost: float = Field(..., description="Cost for output tokens in USD")
    total_cost: float = Field(..., description="Total cost in USD")


class UsageMetrics(BaseModel):
    """Combined usage and cost metrics — internal record saved to DB"""
    agent_id: str = Field(..., description="ID of the agent handling the request")
    tenant_id: Optional[str] = Field(None, description="Tenant ID")
    model: str = Field(..., description="Model name (e.g., gpt-4, gpt-5.2)")
    provider: str = Field(..., description="Provider name (e.g., openai, meta-llama)")
    operation_type: str = Field(
        "retrieval_llm",
        description="Type of operation: ingestion_embedding | retrieval_embedding | retrieval_llm"
    )
    src_id: Optional[str] = Field(None, description="Source document ID (ingestion only)")
    tokens: TokenUsage = Field(..., description="Token usage details")
    cost: CostBreakdown = Field(..., description="Cost breakdown")
    num_requests: int = Field(1, description="Number of API requests made (batches for embedding)")
    num_api_calls: int = Field(1, description="Number of actual LLM/embedding API calls made")


# ============================================================================
# INGESTION RESPONSE MODELS
# ============================================================================

class IngestionEmbeddingEntry(BaseModel):
    """Cost entry for a single ingested source document"""
    input_tokens: int = Field(..., description="Input tokens for this source")
    output_tokens: int = Field(0, description="Output tokens (always 0 for embeddings)")
    cost: float = Field(..., description="Embedding cost for this source in USD")
    source_id: str = Field(..., description="Source document ID")
    num_batches: int = Field(1, description="Number of API batches used to embed this source")


class IngestionCost(BaseModel):
    """Aggregated ingestion embedding cost breakdown"""
    embeddings: List[IngestionEmbeddingEntry] = Field(
        default_factory=list,
        description="Per-source embedding cost entries"
    )
    total_cost: float = Field(0.0, description="Total embedding cost across all sources")
    avg_doc_cost: float = Field(0.0, description="Average embedding cost per source document")
    total_input_tokens: int = Field(0, description="Total input tokens across all sources")
    total_output_tokens: int = Field(0, description="Total output tokens (always 0)")
    total_tokens: int = Field(0, description="Total tokens across all sources")
    model: Optional[str] = Field(None, description="Embedding model used")
    total_batches: int = Field(0, description="Total number of API batches across all sources")


# ============================================================================
# RETRIEVAL RESPONSE MODELS
# ============================================================================

class PerModelCostBreakdown(BaseModel):
    """Per-model cost breakdown entry within a retrieval operation"""
    model: str = Field(..., description="Model name")
    input_tokens: int = Field(0, description="Total input tokens for this model")
    output_tokens: int = Field(0, description="Total output tokens for this model")
    total_cost: float = Field(0.0, description="Total cost for this model in USD")
    req_count: int = Field(0, description="Number of tracking invocations for this model")
    num_api_calls: int = Field(0, description="Total actual API calls made for this model")


class RetrieverSearchMetrics(BaseModel):
    """Cost metrics for retrieval-time LLM (search/answer generation)"""
    input_tokens: int = Field(0, description="Total input tokens")
    output_tokens: int = Field(0, description="Total output tokens")
    model: Optional[str] = Field(None, description="LLM model used (last model if multiple)")
    total_cost: float = Field(0.0, description="Total LLM cost in USD")
    avg_cost: float = Field(0.0, description="Average cost per search request")
    req_count: int = Field(0, description="Number of tracking invocations made")
    num_api_calls: int = Field(0, description="Total actual API calls made")
    model_breakdown: List[PerModelCostBreakdown] = Field(
        default_factory=list,
        description="Per-model cost breakdown (one entry per distinct model used)"
    )


class RetrieverEmbeddingMetrics(BaseModel):
    """Cost metrics for retrieval-time query embedding"""
    input_tokens: int = Field(0, description="Total input tokens")
    output_tokens: int = Field(0, description="Total output tokens (always 0)")
    model: Optional[str] = Field(None, description="Embedding model used (last model if multiple)")
    total_cost: float = Field(0.0, description="Total embedding cost in USD")
    avg_cost: float = Field(0.0, description="Average cost per query")
    num_api_calls: int = Field(0, description="Total number of embedding API calls made")
    model_breakdown: List[PerModelCostBreakdown] = Field(
        default_factory=list,
        description="Per-model cost breakdown (one entry per distinct embedding model used)"
    )


class RetrieverCost(BaseModel):
    """Full retrieval cost breakdown"""
    search: RetrieverSearchMetrics = Field(default_factory=RetrieverSearchMetrics)
    embedding: RetrieverEmbeddingMetrics = Field(default_factory=RetrieverEmbeddingMetrics)


# ============================================================================
# TOP-LEVEL AGENT COST RESPONSE
# ============================================================================

class AgentCostResponse(BaseModel):
    """Full structured cost response for an agent"""
    agent_id: str = Field(..., description="Agent ID")
    tenant_id: Optional[str] = Field(None, description="Tenant ID")
    ingestion: IngestionCost = Field(default_factory=IngestionCost)
    retrieval: RetrieverCost = Field(default_factory=RetrieverCost)


class AllAgentsCostSummary(BaseModel):
    """Flat cost summary for a single agent, used in the /cost/all response"""
    agent_id: str = Field(..., description="Agent ID")
    isActive: bool = Field(..., description="Whether the agent still exists (False if deleted)")
    input_tokens: int = Field(..., description="Total input tokens across all operations")
    output_tokens: int = Field(..., description="Total output tokens across all operations")
    total_tokens: int = Field(..., description="Total tokens across all operations")
    number_of_queries: int = Field(..., description="Number of retrieval LLM queries made")
    total_cost: float = Field(..., description="Total cost in USD across all operations")
    average_cost_per_query: float = Field(..., description="Average cost per retrieval query in USD")


class ModelPricing(BaseModel):
    """Pricing configuration for a model"""
    model: str = Field(..., description="Model identifier")
    provider: str = Field(..., description="Provider name")
    input_price_per_million: float = Field(..., description="Price per 1M input tokens in USD")
    output_price_per_million: float = Field(..., description="Price per 1M output tokens in USD")


# ============================================================================
# PRICING CONSTANTS - Updated as of February 2024
# ============================================================================

# Unified model pricing (per 1 million tokens in USD)
MODEL_PRICING = {
    # ── OpenAI LLMs ──────────────────────────────────────────────────────────
    "gpt-4.1": ModelPricing(
        model="gpt-4.1",
        provider="openai",
        input_price_per_million=2.00,
        output_price_per_million=8.00
    ),
    "gpt-4.1-mini": ModelPricing(
        model="gpt-4.1-mini",
        provider="openai",
        input_price_per_million=0.40,
        output_price_per_million=1.60
    ),
    "gpt-4o": ModelPricing(
        model="gpt-4o",
        provider="openai",
        input_price_per_million=2.50,
        output_price_per_million=10.00
    ),
    "gpt-4o-mini": ModelPricing(
        model="gpt-4o-mini",
        provider="openai",
        input_price_per_million=0.15,
        output_price_per_million=0.60
    ),
    "gpt-5.2": ModelPricing(
        model="gpt-5.2",
        provider="openai",
        input_price_per_million=1.75,
        output_price_per_million=14.00
    ),
    "gpt-4-turbo": ModelPricing(
        model="gpt-4-turbo",
        provider="openai",
        input_price_per_million=10.00,
        output_price_per_million=30.00
    ),
    "gpt-4.1-nano": ModelPricing(
        model="gpt-4.1-nano",
        provider="openai",
        input_price_per_million=0.10,
        output_price_per_million=0.40
    ),
    "gpt-3.5-turbo": ModelPricing(
        model="gpt-3.5-turbo",
        provider="openai",
        input_price_per_million=0.50,
        output_price_per_million=1.50
    ),
    # ── Meta Llama LLMs (self-hosted, zero cost) ──────────────────────────────
    "self-hosted": ModelPricing(
        model="self-hosted",
        provider="meta-llama",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    "llama-3.3-70b-instruct": ModelPricing(
        model="llama-3.3-70b-instruct",
        provider="meta-llama",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    "llama-3.1-405b-instruct": ModelPricing(
        model="llama-3.1-405b-instruct",
        provider="meta-llama",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    "llama-3.1-70b-instruct": ModelPricing(
        model="llama-3.1-70b-instruct",
        provider="meta-llama",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    "llama-3.1-8b-instruct": ModelPricing(
        model="llama-3.1-8b-instruct",
        provider="meta-llama",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    "llama-3.2-90b-instruct": ModelPricing(
        model="llama-3.2-90b-instruct",
        provider="meta-llama",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    "llama-3.2-11b-instruct": ModelPricing(
        model="llama-3.2-11b-instruct",
        provider="meta-llama",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    "llama-3.2-3b-instruct": ModelPricing(
        model="llama-3.2-3b-instruct",
        provider="meta-llama",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    "llama-3.2-1b-instruct": ModelPricing(
        model="llama-3.2-1b-instruct",
        provider="meta-llama",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    "llama-3-70b-instruct": ModelPricing(
        model="llama-3-70b-instruct",
        provider="meta-llama",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    "llama-3-8b-instruct": ModelPricing(
        model="llama-3-8b-instruct",
        provider="meta-llama",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    # ── Unistack LLMs ─────────────────────────────────────────────────────────
    "intellirag-gpt-5.2": ModelPricing(
        model="intellirag-gpt-5.2",
        provider="unistack",
        input_price_per_million=1.75,
        output_price_per_million=14.00
    ),
    "intellirag-gpt-4o-mini": ModelPricing(
        model="intellirag-gpt-4o-mini",
        provider="unistack",
        input_price_per_million=0.15,
        output_price_per_million=0.60
    ),
    "intellirag-gpt-4o": ModelPricing(
        model="intellirag-gpt-4o",
        provider="unistack",
        input_price_per_million=2.50,
        output_price_per_million=10.00
    ),
    # ── Embedding models (input pricing only) ────────────────────────────────
    "text-embedding-3-small": ModelPricing(
        model="text-embedding-3-small",
        provider="openai",
        input_price_per_million=0.02,
        output_price_per_million=0.0
    ),
    "text-embedding-3-large": ModelPricing(
        model="text-embedding-3-large",
        provider="openai",
        input_price_per_million=0.13,
        output_price_per_million=0.0
    ),
    "text-embedding-ada-002": ModelPricing(
        model="text-embedding-ada-002",
        provider="openai",
        input_price_per_million=0.10,
        output_price_per_million=0.0
    ),
    "BAAI/bge-large-en-v1.5": ModelPricing(
        model="BAAI/bge-large-en-v1.5",
        provider="bge",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    ),
    "intellirag-text-embedding-3-small": ModelPricing(
        model="intellirag-text-embedding-3-small",
        provider="unistack",
        input_price_per_million=0.02,
        output_price_per_million=0.0
    ),
}

# Embedding model keys — used to distinguish embeddings from LLMs when filtering
EMBEDDING_MODEL_KEYS = {
    "text-embedding-3-small",
    "text-embedding-3-large",
    "text-embedding-ada-002",
    "BAAI/bge-large-en-v1.5",
    "intellirag-text-embedding-3-small",
}

# Convenience alias kept for backward compatibility with helpers that reference it directly
EMBEDDING_PRICING = {k: MODEL_PRICING[k] for k in EMBEDDING_MODEL_KEYS}


# ============================================================================
# SAVINGS RESPONSE MODELS
# ============================================================================

class IngestionSavingsResponse(BaseModel):
    """Cost savings for ingestion embedding vs the most expensive embedding model"""
    agent_id: str = Field(..., description="Agent ID")
    actual_model: Optional[str] = Field(None, description="Embedding model actually used")
    actual_cost: float = Field(..., description="Actual ingestion embedding cost in USD")
    benchmark_model: str = Field(..., description="Most expensive embedding model used as benchmark")
    benchmark_cost: float = Field(..., description="Cost if the benchmark model had been used in USD")
    cost_saved: float = Field(..., description="Cost saved vs benchmark (benchmark_cost - actual_cost) in USD")
    total_input_tokens: int = Field(..., description="Total input tokens across all ingested sources")


class PerModelSavingsEntry(BaseModel):
    """Per-model savings breakdown entry"""
    actual_model: str = Field(..., description="Model name")
    actual_cost: float = Field(..., description="Actual cost for this model in USD")
    benchmark_model: str = Field(..., description="Most expensive model used as benchmark")
    benchmark_cost: float = Field(..., description="Cost if the benchmark model had been used in USD")
    cost_saved: float = Field(..., description="Cost saved vs benchmark for this model in USD")
    input_tokens: int = Field(..., description="Input tokens for this model")
    output_tokens: int = Field(..., description="Output tokens for this model")


class RetrievalSavingsDetail(BaseModel):
    """Savings detail for one component of retrieval (LLM or embedding)"""
    actual_model: Optional[str] = Field(None, description="Model(s) actually used (comma-separated if multiple)")
    actual_cost: float = Field(..., description="Actual cost in USD")
    benchmark_model: str = Field(..., description="Most expensive model used as benchmark")
    benchmark_cost: float = Field(..., description="Cost if the benchmark model had been used in USD")
    cost_saved: float = Field(..., description="Cost saved vs benchmark in USD")
    input_tokens: int = Field(..., description="Total input tokens")
    output_tokens: int = Field(..., description="Total output tokens")
    model_breakdown: List[PerModelSavingsEntry] = Field(
        default_factory=list,
        description="Per-model savings breakdown (one entry per distinct model used)"
    )


class RetrievalSavingsResponse(BaseModel):
    """Cost savings for retrieval (LLM + embedding) vs the most expensive models"""
    agent_id: str = Field(..., description="Agent ID")
    llm: RetrievalSavingsDetail = Field(..., description="Savings breakdown for the retrieval LLM")
    embedding: RetrievalSavingsDetail = Field(..., description="Savings breakdown for the retrieval embedding")
    total_cost_saved: float = Field(..., description="Total cost saved across LLM and embedding in USD")


# ============================================================================
# UNIFIED METRICS REQUEST / RESPONSE MODELS
# ============================================================================

class MetricsRequest(BaseModel):
    """Unified payload for metrics queries"""
    agent_id: Optional[str] = Field(None, description="Agent ID (required when entity_type is 'agent')")
    tenant_id: Optional[str] = Field(None, description="Tenant ID")
    metric_type: str = Field("cost", description="Type of metric to fetch (currently only 'cost')")
    entity_type: str = Field(..., description="Scope of the query: 'agent' or 'tenant'")
    provider: Optional[str] = Field(None, description="Provider name. If 'unistack', fetches metrics from the Unistack monitor API instead of the local DB.")
    days: Optional[int] = Field(None, description="Number of days for the period (1=daily, 7=weekly, 30=monthly). Used when provider is 'unistack'.")

class AgentMetricsData(BaseModel):
    """Aggregated cost data returned for a single agent"""
    cost: "AgentCostResponse" = Field(..., description="Full cost breakdown for the agent")
    ingestion_savings: Optional["IngestionSavingsResponse"] = Field(None, description="Ingestion cost savings")
    retrieval_savings: Optional["RetrievalSavingsResponse"] = Field(None, description="Retrieval cost savings")


class MetricsResponse(BaseModel):
    """Unified metrics response — shape depends on entity_type"""
    entity_type: str = Field(..., description="'agent' or 'tenant'")
    agent_id: Optional[str] = Field(None, description="Agent ID (present when entity_type is 'agent')")
    tenant_id: Optional[str] = Field(None, description="Tenant ID")
    # Populated when entity_type == "agent"
    agent_data: Optional[AgentMetricsData] = Field(None, description="Agent-level cost and savings data")
    # Populated when entity_type == "tenant"
    agents: Optional[List["AllAgentsCostSummary"]] = Field(None, description="Cost summary for all agents under the tenant")


def get_model_pricing(model: str, model_type: str = "llm") -> ModelPricing:
    """
    Get pricing for a specific model.

    Args:
        model: Model name (e.g. "gpt-4o", "text-embedding-3-small")
        model_type: "llm" or "embedding" (default: "llm")

    Returns:
        ModelPricing object with pricing information, or zero-cost fallback for unknown models.
    """
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]

    # Fallback for unknown models
    return ModelPricing(
        model=model,
        provider="unknown",
        input_price_per_million=0.0,
        output_price_per_million=0.0
    )
