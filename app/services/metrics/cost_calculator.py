"""
Cost calculator for LLM token usage with agent-level tracking.
"""

from typing import Dict, List, Optional
from app.schemas.metrics import (
    ModelPricing, TokenUsage, CostBreakdown, UsageMetrics, get_model_pricing,
    EMBEDDING_PRICING, MODEL_PRICING, EMBEDDING_MODEL_KEYS,
    IngestionSavingsResponse, RetrievalSavingsResponse, RetrievalSavingsDetail,
    PerModelSavingsEntry,
)
from .token_counter import count_tokens
from app.utils.db.metrics import (
    save_agent_cost,
    get_agent_costs,
    get_agent_total_cost_from_db,
    get_agent_cost_summary_from_db,
    get_agent_cost_breakdown_from_db,
    get_agent_cost_detailed_from_db,
    get_all_agents_cost_summary_from_db,
    get_agents_cost_summary_by_tenant_from_db,
    delete_agent_costs
)


async def track_agent_embedding_cost(
    agent_id: str,
    embedding_model: str,
    embedding_provider: str,
    text: str,
    tenant_id: Optional[str] = None,
    num_of_api_calls: int = 1,
) -> UsageMetrics:
    """
    Calculate cost for embedding and automatically add it to agent's total.

    Args:
        agent_id: The agent ID for cost tracking
        embedding_model: Embedding model name (e.g., "text-embedding-3-small")
        embedding_provider: Provider name (e.g., "openai", "bge")
        text: The text to embed (query or document)

    Returns:
        UsageMetrics object with embedding cost information

    Example:
        >>> metrics = track_agent_embedding_cost(
        ...     agent_id="agent_123",
        ...     embedding_model="text-embedding-3-small",
        ...     embedding_provider="openai",
        ...     text="What is machine learning?"
        ... )
        >>> print(f"Embedding cost: ${metrics.cost.total_cost:.6f}")
        Embedding cost: $0.000005
    """
    # Step 1: Get pricing for embedding model
    model_pricing = get_model_pricing(embedding_model, model_type="embedding")

    # Step 2: Count tokens (only input tokens for embeddings)
    input_tokens = count_tokens(text, provider=embedding_provider, model=embedding_model)

    # Step 3: Create token usage (embeddings have no output tokens)
    token_usage = TokenUsage(
        input_tokens=input_tokens,
        output_tokens=0,
        total_tokens=input_tokens
    )

    # Step 4: Calculate cost (only input cost for embeddings)
    input_cost = (input_tokens / 1_000_000) * model_pricing.input_price_per_million

    cost_breakdown = CostBreakdown(
        input_cost=round(input_cost, 6),
        output_cost=0.0,
        total_cost=round(input_cost, 6)
    )

    # Step 5: Create usage metrics
    usage_metrics = UsageMetrics(
        agent_id=agent_id,
        tenant_id=tenant_id,
        model=embedding_model,
        provider=embedding_provider,
        operation_type="retrieval_embedding",
        tokens=token_usage,
        cost=cost_breakdown,
        num_api_calls=num_of_api_calls,
    )

    # Step 6: Save to database
    await save_agent_cost(usage_metrics)

    return usage_metrics


async def track_agent_query_cost(
    agent_id: str,
    model: str,
    input_query: str,
    output_answer: str,
    tenant_id: Optional[str] = None,
    num_of_api_calls: int = 1,
) -> UsageMetrics:
    """
    Calculate cost for a query and automatically add it to agent's total.

    This is the main function to use - it handles everything:
    1. Gets model pricing
    2. Counts tokens
    3. Calculates cost
    4. Adds to agent's running total
    5. Returns usage metrics

    Args:
        agent_id: The agent ID for cost tracking
        model: Model name (e.g., "gpt-4", "gpt-5.2")
        provider: Provider name (e.g., "openai", "meta-llama")
        input_query: The input query text
        output_answer: The generated answer text

    Returns:
        UsageMetrics object with complete token usage and cost information

    Example:
        >>> metrics = track_agent_query_cost(
        ...     agent_id="agent_123",
        ...     model="gpt-4",
        ...     provider="openai",
        ...     input_query="What is AI?",
        ...     output_answer="AI is artificial intelligence..."
        ... )
        >>> print(f"Cost: ${metrics.cost.total_cost:.6f}")
        Cost: $0.000450
    """
    # Step 1: Get pricing for model
    model_pricing = get_model_pricing(model)
    provider = model_pricing.provider
    # Step 2: Count tokens
    input_tokens = count_tokens(input_query, provider=provider, model=model)
    output_tokens = count_tokens(output_answer, provider=provider, model=model)

    # Step 3: Create token usage
    token_usage = TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens
    )

    # Step 4: Calculate cost
    input_cost = (input_tokens / 1_000_000) * model_pricing.input_price_per_million
    output_cost = (output_tokens / 1_000_000) * model_pricing.output_price_per_million

    cost_breakdown = CostBreakdown(
        input_cost=round(input_cost, 6),
        output_cost=round(output_cost, 6),
        total_cost=round(input_cost + output_cost, 6)
    )

    # Step 5: Create usage metrics
    usage_metrics = UsageMetrics(
        agent_id=agent_id,
        tenant_id=tenant_id,
        model=model,
        provider=provider,
        operation_type="retrieval_llm",
        tokens=token_usage,
        cost=cost_breakdown,
        num_api_calls=num_of_api_calls,
    )

    # Step 6: Save to database
    await save_agent_cost(usage_metrics)

    return usage_metrics


async def track_agent_query_cost_from_tokens(
    agent_id: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    tenant_id: Optional[str] = None,
    num_of_api_calls: int = 1,
) -> UsageMetrics:
    """
    Calculate cost for a query using pre-counted tokens and save to agent's total.

    Use this when token counts are already known (e.g. from the LLM API response),
    skipping the local token counting step.

    Args:
        agent_id: The agent ID for cost tracking
        model: Model name (e.g., "gpt-4o-mini")
        provider: Provider name (e.g., "openai")
        input_tokens: Pre-counted input token count
        output_tokens: Pre-counted output token count
        tenant_id: Optional tenant ID
        num_of_api_calls: Number of API calls represented by this record

    Returns:
        UsageMetrics object with complete token usage and cost information
    """
    model_pricing = get_model_pricing(model)
    provider = model_pricing.provider

    input_cost = (input_tokens / 1_000_000) * model_pricing.input_price_per_million
    output_cost = (output_tokens / 1_000_000) * model_pricing.output_price_per_million

    token_usage = TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )
    cost_breakdown = CostBreakdown(
        input_cost=round(input_cost, 6),
        output_cost=round(output_cost, 6),
        total_cost=round(input_cost + output_cost, 6),
    )

    usage_metrics = UsageMetrics(
        agent_id=agent_id,
        tenant_id=tenant_id,
        model=model,
        provider=provider,
        operation_type="retrieval_llm",
        tokens=token_usage,
        cost=cost_breakdown,
        num_api_calls=num_of_api_calls,
    )

    await save_agent_cost(usage_metrics)

    return usage_metrics


async def track_agent_search_cost(
    agent_id: str,
    tenant_id: Optional[str],
    embedding_model: str,
    embedding_provider: str,
    llm_model: str,
    llm_provider: str,
    query_text: str,
    output_answer: str,
) -> tuple:
    """
    Calculate and save both embedding cost (for query) and LLM cost (for answer)
    in a single call. Returns (embedding_metrics, llm_metrics).

    Args:
        agent_id: The agent ID for cost tracking
        tenant_id: The tenant ID
        embedding_model: Embedding model name (e.g., "text-embedding-3-small")
        embedding_provider: Provider name (e.g., "openai", "bge")
        llm_model: LLM model name (e.g., "gpt-4o-mini")
        llm_provider: LLM provider name (e.g., "openai")
        query_text: The user query (used for both embedding and LLM input)
        output_answer: The generated answer text

    Returns:
        Tuple of (embedding UsageMetrics, llm UsageMetrics)
    """
    embedding_metrics = await track_agent_embedding_cost(
        agent_id=agent_id,
        embedding_model=embedding_model,
        embedding_provider=embedding_provider,
        text=query_text,
        tenant_id=tenant_id,
    )
    llm_metrics = await track_agent_query_cost(
        agent_id=agent_id,
        model=llm_model,
        input_query=query_text,
        output_answer=output_answer,
        tenant_id=tenant_id,
    )
    return embedding_metrics, llm_metrics


async def get_agent_total_cost(agent_id: str) -> float:
    """
    Get the total accumulated cost for an agent from database.

    Args:
        agent_id: The agent ID to get costs for

    Returns:
        Total cost in USD across all requests

    Example:
        >>> total = await get_agent_total_cost("agent_123")
        >>> print(f"Total: ${total:.4f}")
        Total: $1.2345
    """
    return await get_agent_total_cost_from_db(agent_id)


async def get_agent_cost_summary(agent_id: str) -> Optional[Dict]:
    """
    Get summary of agent's costs from database.

    Args:
        agent_id: The agent ID to get summary for

    Returns:
        Dictionary with cost summary or None if agent not found

    Example:
        >>> summary = await get_agent_cost_summary("agent_123")
        >>> print(summary)
        {
            'agent_id': 'agent_123',
            'total_cost': 1.234567,
            'total_requests': 15,
            'total_tokens': 20000,
            'average_cost_per_request': 0.082304
        }
    """
    return await get_agent_cost_summary_from_db(agent_id)


async def get_agent_cost_detailed(agent_id: str):
    """
    Get the full structured cost breakdown (ing + rtvr) for an agent.

    Returns:
        AgentCostResponse or None if no records exist
    """
    return await get_agent_cost_detailed_from_db(agent_id)


async def get_agent_cost_breakdown(agent_id: str) -> Optional[Dict]:
    """
    Get detailed cost breakdown for an agent from database.

    Args:
        agent_id: The agent ID to get breakdown for

    Returns:
        Dictionary with detailed cost information or None if agent not found

    Example:
        >>> breakdown = await get_agent_cost_breakdown("agent_123")
        >>> print(breakdown['cost_by_model'])
        {'gpt-4': 1.0, 'gpt-3.5-turbo': 0.2345}
    """
    return await get_agent_cost_breakdown_from_db(agent_id)


async def track_ingestion_embedding_cost(
    agent_id: str,
    tenant_id: str,
    src_id: str,
    embedding_model: str,
    embedding_provider: str,
    texts: List[str],
    num_requests: int = 1,
) -> UsageMetrics:
    """
    Calculate, save, and print cost for all chunk embeddings produced during ingestion.
    All chunks for a source are aggregated into a single DB record tagged as
    operation_type='ingestion_embedding'.

    Args:
        agent_id: The agent ID
        tenant_id: The tenant ID
        src_id: The source document ID being ingested
        embedding_model: Embedding model name (e.g., "text-embedding-3-small")
        embedding_provider: Provider name (e.g., "openai", "bge")
        texts: List of chunk texts that were embedded

    Returns:
        UsageMetrics for this source's ingestion embedding
    """
    model_pricing = get_model_pricing(embedding_model, model_type="embedding")

    # Sum tokens across all chunks — one aggregated record per source
    src_ip_token = sum(
        count_tokens(text, provider=embedding_provider, model=embedding_model)
        for text in texts
    )
    src_cost = round((src_ip_token / 1_000_000) * model_pricing.input_price_per_million, 6)

    token_usage = TokenUsage(
        input_tokens=src_ip_token,
        output_tokens=0,
        total_tokens=src_ip_token,
    )
    cost_breakdown = CostBreakdown(
        input_cost=src_cost,
        output_cost=0.0,
        total_cost=src_cost,
    )

    usage_metrics = UsageMetrics(
        agent_id=agent_id,
        tenant_id=tenant_id,
        model=embedding_model,
        provider=embedding_provider,
        operation_type="ingestion_embedding",
        src_id=src_id,
        tokens=token_usage,
        cost=cost_breakdown,
        num_requests=num_requests,
    )

    await save_agent_cost(usage_metrics)

    print(
        f"\n[INGESTION COST] agent={agent_id} | src={src_id} | "
        f"chunks={len(texts)} | tokens={src_ip_token} | requests={num_requests} | cost=${src_cost:.6f}"
    )

    return usage_metrics


async def get_all_agents_cost():
    """
    Get a flat cost summary for all agents.

    Returns:
        List of AllAgentsCostSummary objects
    """
    return await get_all_agents_cost_summary_from_db()


async def get_agents_cost_by_tenant(tenant_id: str):
    """
    Get a flat cost summary for agents belonging to the given tenant.

    Returns:
        List of AllAgentsCostSummary objects
    """
    return await get_agents_cost_summary_by_tenant_from_db(tenant_id)


def _most_expensive_embedding_model() -> ModelPricing:
    """Return the embedding model with the highest input price per million tokens."""
    return max(EMBEDDING_PRICING.values(), key=lambda p: p.input_price_per_million)


def _most_expensive_llm_model() -> ModelPricing:
    """Return the LLM model with the highest combined (input + output) price per million tokens."""
    llm_models = {k: v for k, v in MODEL_PRICING.items() if k not in EMBEDDING_MODEL_KEYS}
    return max(llm_models.values(), key=lambda p: p.input_price_per_million + p.output_price_per_million)


async def get_ingestion_savings(agent_id: str) -> Optional[IngestionSavingsResponse]:
    """
    Calculate cost savings on ingestion for an agent.

    Savings = cost at most expensive embedding model - actual ingestion cost.

    Returns:
        IngestionSavingsResponse or None if no ingestion records exist
    """
    agent_data = await get_agent_cost_detailed(agent_id)
    if agent_data is None:
        return None

    ingestion = agent_data.ingestion
    if not ingestion.embeddings:
        return None

    benchmark = _most_expensive_embedding_model()
    total_tokens = ingestion.total_input_tokens
    benchmark_cost = round((total_tokens / 1_000_000) * benchmark.input_price_per_million, 6)
    actual_cost = ingestion.total_cost
    cost_saved = round(benchmark_cost - actual_cost, 6)

    return IngestionSavingsResponse(
        agent_id=agent_id,
        actual_model=ingestion.model,
        actual_cost=actual_cost,
        benchmark_model=benchmark.model,
        benchmark_cost=benchmark_cost,
        cost_saved=cost_saved,
        total_input_tokens=total_tokens,
    )


async def get_retrieval_savings(agent_id: str) -> Optional[RetrievalSavingsResponse]:
    """
    Calculate cost savings on retrieval for an agent.

    LLM savings   = cost at most expensive LLM model - actual retrieval LLM cost.
    Emb savings   = cost at most expensive embedding model - actual retrieval embedding cost.
    Total savings = LLM savings + embedding savings.

    Returns:
        RetrievalSavingsResponse or None if no retrieval records exist
    """
    agent_data = await get_agent_cost_detailed(agent_id)
    if agent_data is None:
        return None

    retrieval = agent_data.retrieval
    search = retrieval.search
    emb = retrieval.embedding

    if search.req_count == 0 and emb.input_tokens == 0:
        return None

    benchmark_llm = _most_expensive_llm_model()
    benchmark_emb = _most_expensive_embedding_model()

    # ── LLM savings — per model then aggregate ───────────────────────────────
    llm_model_savings: List[PerModelSavingsEntry] = []
    for entry in search.model_breakdown:
        bm_cost = round(
            (entry.input_tokens / 1_000_000) * benchmark_llm.input_price_per_million
            + (entry.output_tokens / 1_000_000) * benchmark_llm.output_price_per_million,
            6,
        )
        llm_model_savings.append(PerModelSavingsEntry(
            actual_model=entry.model,
            actual_cost=entry.total_cost,
            benchmark_model=benchmark_llm.model,
            benchmark_cost=bm_cost,
            cost_saved=round(bm_cost - entry.total_cost, 6),
            input_tokens=entry.input_tokens,
            output_tokens=entry.output_tokens
        ))

    benchmark_llm_cost = round(sum(e.benchmark_cost for e in llm_model_savings), 6)
    llm_cost_saved = round(benchmark_llm_cost - search.total_cost, 6)
    llm_actual_models = ", ".join(e.actual_model for e in llm_model_savings) if llm_model_savings else search.model

    # ── Embedding savings — per model then aggregate ─────────────────────────
    emb_model_savings: List[PerModelSavingsEntry] = []
    for entry in emb.model_breakdown:
        bm_cost = round(
            (entry.input_tokens / 1_000_000) * benchmark_emb.input_price_per_million, 6
        )
        emb_model_savings.append(PerModelSavingsEntry(
            actual_model=entry.model,
            actual_cost=entry.total_cost,
            benchmark_model=benchmark_emb.model,
            benchmark_cost=bm_cost,
            cost_saved=round(bm_cost - entry.total_cost, 6),
            input_tokens=entry.input_tokens,
            output_tokens=entry.output_tokens,
        ))

    benchmark_emb_cost = round(sum(e.benchmark_cost for e in emb_model_savings), 6)
    emb_cost_saved = round(benchmark_emb_cost - emb.total_cost, 6)
    emb_actual_models = ", ".join(e.actual_model for e in emb_model_savings) if emb_model_savings else emb.model

    return RetrievalSavingsResponse(
        agent_id=agent_id,
        llm=RetrievalSavingsDetail(
            actual_model=llm_actual_models,
            actual_cost=search.total_cost,
            benchmark_model=benchmark_llm.model,
            benchmark_cost=benchmark_llm_cost,
            cost_saved=llm_cost_saved,
            input_tokens=search.input_tokens,
            output_tokens=search.output_tokens,
            model_breakdown=llm_model_savings,
        ),
        embedding=RetrievalSavingsDetail(
            actual_model=emb_actual_models,
            actual_cost=emb.total_cost,
            benchmark_model=benchmark_emb.model,
            benchmark_cost=benchmark_emb_cost,
            cost_saved=emb_cost_saved,
            input_tokens=emb.input_tokens,
            output_tokens=emb.output_tokens,
            model_breakdown=emb_model_savings,
        ),
        total_cost_saved=round(llm_cost_saved + emb_cost_saved, 6),
    )


async def reset_agent_costs(agent_id: Optional[str] = None) -> None:
    """
    Reset cost tracking for an agent or all agents in database.

    Args:
        agent_id: Agent ID to reset, or None to reset all agents

    Example:
        >>> await reset_agent_costs("agent_123")  # Reset specific agent
        >>> await reset_agent_costs()  # Reset all agents
    """
    await delete_agent_costs(agent_id)
