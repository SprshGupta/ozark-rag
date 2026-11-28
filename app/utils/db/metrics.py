"""
Database utility functions for agent cost tracking.
"""
import uuid
from typing import List, Optional, Dict
from utils.db.db_connection import get_sqlite_connection
from app.schemas.metrics import (
    UsageMetrics, TokenUsage, CostBreakdown,
    AgentCostResponse, IngestionCost, IngestionEmbeddingEntry,
    RetrieverCost, RetrieverSearchMetrics, RetrieverEmbeddingMetrics,
    PerModelCostBreakdown, AllAgentsCostSummary,
)


async def save_agent_cost(usage_metrics: UsageMetrics) -> str:
    """
    Save agent cost metrics to the agent_metrics table.

    For ingestion_embedding: inserts a new row per source document.
    For retrieval types: upserts a single accumulated row per (agent_id, operation_type).

    Returns:
        ID of the saved/updated record
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        if usage_metrics.operation_type == "ingestion_embedding":
            record_id = str(uuid.uuid4())
            await cursor.execute(
                """
                INSERT INTO agent_metrics
                    (id, agent_id, tenant_id, operation_type, src_id,
                     ip_token, op_token, ip_cost, op_cost, model, total_cost, req_count, num_api_calls)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    usage_metrics.agent_id,
                    usage_metrics.tenant_id,
                    usage_metrics.operation_type,
                    usage_metrics.src_id,
                    usage_metrics.tokens.input_tokens,
                    usage_metrics.tokens.output_tokens,
                    usage_metrics.cost.input_cost,
                    usage_metrics.cost.output_cost,
                    usage_metrics.model,
                    usage_metrics.cost.total_cost,
                    usage_metrics.num_requests,
                    usage_metrics.num_api_calls,
                ),
            )
        else:
            # One row per (agent_id, operation_type, model) — accumulate per model
            await cursor.execute(
                """
                SELECT id FROM agent_metrics
                WHERE agent_id = ? AND operation_type = ? AND model = ?
                """,
                (usage_metrics.agent_id, usage_metrics.operation_type, usage_metrics.model),
            )
            existing = await cursor.fetchone()

            if existing:
                record_id = existing["id"]
                await cursor.execute(
                    """
                    UPDATE agent_metrics SET
                        ip_token      = ip_token      + ?,
                        op_token      = op_token      + ?,
                        ip_cost       = ip_cost       + ?,
                        op_cost       = op_cost       + ?,
                        total_cost    = total_cost    + ?,
                        req_count     = req_count     + 1,
                        num_api_calls = num_api_calls + ?,
                        tenant_id     = COALESCE(tenant_id, ?)
                    WHERE agent_id = ? AND operation_type = ? AND model = ?
                    """,
                    (
                        usage_metrics.tokens.input_tokens,
                        usage_metrics.tokens.output_tokens,
                        usage_metrics.cost.input_cost,
                        usage_metrics.cost.output_cost,
                        usage_metrics.cost.total_cost,
                        usage_metrics.num_api_calls,
                        usage_metrics.tenant_id,
                        usage_metrics.agent_id,
                        usage_metrics.operation_type,
                        usage_metrics.model,
                    ),
                )
            else:
                record_id = str(uuid.uuid4())
                await cursor.execute(
                    """
                    INSERT INTO agent_metrics
                        (id, agent_id, tenant_id, operation_type,
                         ip_token, op_token, ip_cost, op_cost, total_cost, model, req_count, num_api_calls)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        record_id,
                        usage_metrics.agent_id,
                        usage_metrics.tenant_id,
                        usage_metrics.operation_type,
                        usage_metrics.tokens.input_tokens,
                        usage_metrics.tokens.output_tokens,
                        usage_metrics.cost.input_cost,
                        usage_metrics.cost.output_cost,
                        usage_metrics.cost.total_cost,
                        usage_metrics.model,
                        usage_metrics.num_api_calls,
                    ),
                )

        await conn.commit()
        return record_id

    except Exception as e:
        await conn.rollback()
        raise Exception(f"Error saving agent cost: {str(e)}")
    finally:
        await conn.close()


async def get_agent_costs(agent_id: str) -> List[UsageMetrics]:
    """
    Get all cost records for a specific agent.

    Args:
        agent_id: The agent ID to get costs for

    Returns:
        List of UsageMetrics objects
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute(
            """
            SELECT agent_id, tenant_id, operation_type, src_id,
                   ip_token, op_token, ip_cost, op_cost, total_cost, model
            FROM agent_metrics
            WHERE agent_id = ?
            ORDER BY created_at DESC
            """,
            (agent_id,)
        )
        rows = await cursor.fetchall()
        return [
            UsageMetrics(
                agent_id=row["agent_id"],
                tenant_id=row["tenant_id"],
                model=row["model"],
                provider="",
                operation_type=row["operation_type"],
                src_id=row["src_id"],
                tokens=TokenUsage(
                    input_tokens=row["ip_token"],
                    output_tokens=row["op_token"],
                    total_tokens=row["ip_token"] + row["op_token"],
                ),
                cost=CostBreakdown(
                    input_cost=row["ip_cost"],
                    output_cost=row["op_cost"],
                    total_cost=row["total_cost"],
                ),
            )
            for row in rows
        ]

    except Exception as e:
        raise Exception(f"Error retrieving agent costs: {str(e)}")
    finally:
        await conn.close()


async def get_agent_total_cost_from_db(agent_id: str) -> float:
    """
    Get the total accumulated cost for an agent from database.

    Args:
        agent_id: The agent ID to get total cost for

    Returns:
        Total cost in USD across all requests
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute(
            "SELECT COALESCE(SUM(total_cost), 0.0) AS total FROM agent_metrics WHERE agent_id = ?",
            (agent_id,)
        )
        row = await cursor.fetchone()
        return round(row["total"] or 0.0, 6)

    except Exception as e:
        raise Exception(f"Error calculating total cost: {str(e)}")
    finally:
        await conn.close()


async def get_agent_cost_summary_from_db(agent_id: str) -> Optional[Dict]:
    """
    Get summary of agent's costs from database.

    Args:
        agent_id: The agent ID to get summary for

    Returns:
        Dictionary with cost summary or None if agent has no costs
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute(
            """
            SELECT
                COALESCE(SUM(req_count), 0) AS total_requests,
                COALESCE(SUM(total_cost), 0.0) AS total_cost,
                COALESCE(SUM(ip_token + op_token), 0) AS total_tokens
            FROM agent_metrics
            WHERE agent_id = ?
            """,
            (agent_id,)
        )
        row = await cursor.fetchone()
        total_requests = row["total_requests"] or 0
        if total_requests == 0:
            return None

        total_cost = round(row["total_cost"] or 0.0, 6)
        total_tokens = row["total_tokens"] or 0

        return {
            "agent_id": agent_id,
            "total_cost": total_cost,
            "total_requests": total_requests,
            "total_tokens": total_tokens,
            "average_cost_per_request": round(total_cost / total_requests, 6) if total_requests > 0 else 0.0,
        }

    except Exception as e:
        raise Exception(f"Error getting cost summary: {str(e)}")
    finally:
        await conn.close()


async def get_agent_cost_breakdown_from_db(agent_id: str) -> Optional[Dict]:
    """
    Get detailed cost breakdown for an agent from database.

    Args:
        agent_id: The agent ID to get breakdown for

    Returns:
        Dictionary with detailed cost information or None if agent has no costs
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute(
            """
            SELECT
                COALESCE(SUM(req_count), 0) AS total_requests,
                COALESCE(SUM(total_cost), 0.0) AS total_cost,
                COALESCE(SUM(ip_token), 0) AS ip_tokens,
                COALESCE(SUM(op_token), 0) AS op_tokens,
                COALESCE(SUM(ip_token + op_token), 0) AS total_tokens
            FROM agent_metrics
            WHERE agent_id = ?
            """,
            (agent_id,)
        )
        row = await cursor.fetchone()
        total_requests = row["total_requests"] or 0
        if total_requests == 0:
            return None

        total_cost = round(row["total_cost"] or 0.0, 6)

        await cursor.execute(
            """
            SELECT model, COALESCE(SUM(total_cost), 0.0) AS model_cost
            FROM agent_metrics
            WHERE agent_id = ?
            GROUP BY model
            """,
            (agent_id,)
        )
        cost_by_model: Dict[str, float] = {
            r["model"]: round(r["model_cost"], 6)
            for r in await cursor.fetchall()
        }

        return {
            "agent_id": agent_id,
            "total_cost": total_cost,
            "total_requests": total_requests,
            "total_input_tokens": row["ip_tokens"] or 0,
            "total_output_tokens": row["op_tokens"] or 0,
            "total_tokens": row["total_tokens"] or 0,
            "cost_by_model": cost_by_model,
        }

    except Exception as e:
        raise Exception(f"Error getting cost breakdown: {str(e)}")
    finally:
        await conn.close()


async def get_agent_cost_detailed_from_db(agent_id: str) -> Optional[AgentCostResponse]:
    """
    Build the full structured cost response (ing + rtvr) for an agent.

    Returns:
        AgentCostResponse or None if no records exist
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute(
            "SELECT tenant_id FROM agent_metrics WHERE agent_id = ? LIMIT 1",
            (agent_id,)
        )
        first_row = await cursor.fetchone()
        if not first_row:
            return None

        tenant_id = first_row["tenant_id"]

        # ── Ingestion embeddings — one row per source ────────────────────────
        await cursor.execute(
            """
            SELECT src_id, ip_token, op_token, total_cost, model, req_count
            FROM agent_metrics
            WHERE agent_id = ? AND operation_type = 'ingestion_embedding'
            ORDER BY created_at ASC
            """,
            (agent_id,)
        )
        ing_rows = await cursor.fetchall()

        embedding_entries = [
            IngestionEmbeddingEntry(
                input_tokens=r["ip_token"] or 0,
                output_tokens=r["op_token"] or 0,
                cost=round(r["total_cost"] or 0.0, 6),
                source_id=r["src_id"] or "",
                num_batches=r["req_count"] or 1,
            )
            for r in ing_rows
        ]

        ing_model = ing_rows[0]["model"] if ing_rows else None
        ing_total_cost = round(sum(e.cost for e in embedding_entries), 6)
        ing_total_tokens = sum(e.input_tokens for e in embedding_entries)
        avg_doc_cost = round(ing_total_cost / len(embedding_entries), 6) if embedding_entries else 0.0
        ing_total_batches = sum(e.num_batches for e in embedding_entries)

        ingestion = IngestionCost(
            embeddings=embedding_entries,
            total_cost=ing_total_cost,
            avg_doc_cost=avg_doc_cost,
            total_input_tokens=ing_total_tokens,
            total_output_tokens=0,
            total_tokens=ing_total_tokens,
            model=ing_model,
            total_batches=ing_total_batches,
        )

        # ── Retrieval LLM — one row per model, aggregate totals ──────────────
        await cursor.execute(
            """
            SELECT ip_token, op_token, total_cost, req_count, num_api_calls, model
            FROM agent_metrics
            WHERE agent_id = ? AND operation_type = 'retrieval_llm'
            ORDER BY created_at ASC
            """,
            (agent_id,)
        )
        llm_rows = await cursor.fetchall()
        req_count = sum((r["req_count"] or 0) for r in llm_rows)
        llm_api_calls = sum((r["num_api_calls"] or 0) for r in llm_rows)
        llm_cost_ttl = round(sum((r["total_cost"] or 0.0) for r in llm_rows), 6)
        llm_ip_tokens = sum((r["ip_token"] or 0) for r in llm_rows)
        llm_op_tokens = sum((r["op_token"] or 0) for r in llm_rows)
        last_llm_model = llm_rows[-1]["model"] if llm_rows else None

        llm_breakdown = [
            PerModelCostBreakdown(
                model=r["model"],
                input_tokens=r["ip_token"] or 0,
                output_tokens=r["op_token"] or 0,
                total_cost=round(r["total_cost"] or 0.0, 6),
                req_count=r["req_count"] or 0,
                num_api_calls=r["num_api_calls"] or 0,
            )
            for r in llm_rows
        ]

        search = RetrieverSearchMetrics(
            input_tokens=llm_ip_tokens,
            output_tokens=llm_op_tokens,
            model=last_llm_model,
            total_cost=llm_cost_ttl,
            avg_cost=round(llm_cost_ttl / req_count, 6) if req_count else 0.0,
            req_count=req_count,
            num_api_calls=llm_api_calls,
            model_breakdown=llm_breakdown,
        )

        # ── Retrieval embedding — one row per model, aggregate totals ────────
        await cursor.execute(
            """
            SELECT ip_token, op_token, total_cost, req_count, num_api_calls, model
            FROM agent_metrics
            WHERE agent_id = ? AND operation_type = 'retrieval_embedding'
            ORDER BY created_at ASC
            """,
            (agent_id,)
        )
        emb_rows = await cursor.fetchall()
        emb_req_count = sum((r["req_count"] or 0) for r in emb_rows)
        emb_num_api_calls = sum((r["num_api_calls"] or 0) for r in emb_rows)
        emb_cost_ttl = round(sum((r["total_cost"] or 0.0) for r in emb_rows), 6)
        emb_ip_tokens = sum((r["ip_token"] or 0) for r in emb_rows)
        emb_op_tokens = sum((r["op_token"] or 0) for r in emb_rows)
        last_emb_model = emb_rows[-1]["model"] if emb_rows else None

        emb_breakdown = [
            PerModelCostBreakdown(
                model=r["model"],
                input_tokens=r["ip_token"] or 0,
                output_tokens=r["op_token"] or 0,
                total_cost=round(r["total_cost"] or 0.0, 6),
                req_count=r["req_count"] or 0,
                num_api_calls=r["num_api_calls"] or 0,
            )
            for r in emb_rows
        ]

        retrieval_emb = RetrieverEmbeddingMetrics(
            input_tokens=emb_ip_tokens,
            output_tokens=emb_op_tokens,
            model=last_emb_model,
            total_cost=emb_cost_ttl,
            avg_cost=round(emb_cost_ttl / emb_req_count, 6) if emb_req_count else 0.0,
            num_api_calls=emb_num_api_calls,
            model_breakdown=emb_breakdown,
        )

        return AgentCostResponse(
            agent_id=agent_id,
            tenant_id=tenant_id,
            ingestion=ingestion,
            retrieval=RetrieverCost(search=search, embedding=retrieval_emb),
        )

    except Exception as e:
        raise Exception(f"Error building detailed cost response: {str(e)}")
    finally:
        await conn.close()


async def get_all_agents_cost_summary_from_db() -> List[AllAgentsCostSummary]:
    """
    Return a flat cost summary for every agent that has at least one cost record.

    Aggregates all rows in agent_metrics per agent.
    number_of_queries reflects only retrieval_llm req_count (actual user queries).
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute(
            """
            SELECT
                am.agent_id,
                CASE WHEN a.id IS NOT NULL THEN 1 ELSE 0 END              AS is_active,
                COALESCE(SUM(am.ip_token), 0)                             AS input_tokens,
                COALESCE(SUM(am.op_token), 0)                             AS output_tokens,
                COALESCE(SUM(am.total_cost), 0.0)                         AS total_cost,
                COALESCE(SUM(CASE WHEN am.operation_type = 'retrieval_llm' THEN am.req_count ELSE 0 END), 0) AS number_of_queries
            FROM agent_metrics am
            LEFT JOIN agents a ON a.id = am.agent_id
            GROUP BY am.agent_id
            ORDER BY am.agent_id
            """
        )
        rows = await cursor.fetchall()

        results: List[AllAgentsCostSummary] = []
        for row in rows:
            input_tokens = row["input_tokens"] or 0
            output_tokens = row["output_tokens"] or 0
            total_cost = round(row["total_cost"] or 0.0, 6)
            number_of_queries = row["number_of_queries"] or 0
            results.append(AllAgentsCostSummary(
                agent_id=row["agent_id"],
                isActive=bool(row["is_active"]),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                number_of_queries=number_of_queries,
                total_cost=total_cost,
                average_cost_per_query=round(total_cost / number_of_queries, 6) if number_of_queries else 0.0,
            ))

        return results

    except Exception as e:
        raise Exception(f"Error retrieving all-agents cost summary: {str(e)}")
    finally:
        await conn.close()


async def get_agents_cost_summary_by_tenant_from_db(tenant_id: str) -> List[AllAgentsCostSummary]:
    """
    Return a flat cost summary for agents belonging to the given tenant_id.

    Filters by agents.tenant_id, then LEFT JOINs agent_metrics on agent_id.
    number_of_queries reflects only retrieval_llm req_count (actual user queries).
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute(
            """
            SELECT
                am.agent_id                                                   AS agent_id,
                CASE WHEN a.id IS NOT NULL THEN 1 ELSE 0 END                 AS is_active,
                COALESCE(SUM(am.ip_token), 0)                                AS input_tokens,
                COALESCE(SUM(am.op_token), 0)                                AS output_tokens,
                COALESCE(SUM(am.total_cost), 0.0)                            AS total_cost,
                COALESCE(SUM(CASE WHEN am.operation_type = 'retrieval_llm' THEN am.req_count ELSE 0 END), 0) AS number_of_queries
            FROM agent_metrics am
            LEFT JOIN agents a ON am.agent_id = a.id
            WHERE am.tenant_id = ?
            GROUP BY am.agent_id
            ORDER BY am.agent_id
            """,
            (tenant_id,)
        )
        rows = await cursor.fetchall()

        results: List[AllAgentsCostSummary] = []
        for row in rows:
            input_tokens = row["input_tokens"] or 0
            output_tokens = row["output_tokens"] or 0
            total_cost = round(row["total_cost"] or 0.0, 6)
            number_of_queries = row["number_of_queries"] or 0
            results.append(AllAgentsCostSummary(
                agent_id=row["agent_id"],
                isActive=bool(row["is_active"]),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                number_of_queries=number_of_queries,
                total_cost=total_cost,
                average_cost_per_query=round(total_cost / number_of_queries, 6) if number_of_queries else 0.0,
            ))

        return results

    except Exception as e:
        raise Exception(f"Error retrieving agents cost summary for tenant '{tenant_id}': {str(e)}")
    finally:
        await conn.close()


async def agent_metrics_tenant_id_sync() -> dict:
    """
    Scan agent_metrics rows where tenant_id IS NULL and update them with the
    correct tenant_id fetched from the agents table.

    Returns:
        dict with 'agents_updated' (number of distinct agents fixed) and
        'rows_updated' (total rows updated).
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        # Find all distinct agent_ids in agent_metrics
        await cursor.execute(
            """
            SELECT DISTINCT agent_id
            FROM agent_metrics
            """
        )
        rows = await cursor.fetchall()
        agent_ids = [r["agent_id"] for r in rows]

        agents_updated = 0
        rows_updated = 0

        for agent_id in agent_ids:
            await cursor.execute(
                "SELECT tenant_id FROM agents WHERE id = ?",
                (agent_id,)
            )
            agent_row = await cursor.fetchone()
            if agent_row and agent_row["tenant_id"]:
                result = await cursor.execute(
                    """
                    UPDATE agent_metrics
                    SET tenant_id = ?
                    WHERE agent_id = ?
                    """,
                    (agent_row["tenant_id"], agent_id)
                )
                updated = cursor.rowcount
                if updated > 0:
                    agents_updated += 1
                    rows_updated += updated

        await conn.commit()
        return {"agents_updated": agents_updated, "rows_updated": rows_updated}

    except Exception as e:
        await conn.rollback()
        raise Exception(f"Error syncing agent_metrics tenant_id: {str(e)}")
    finally:
        await conn.close()


async def delete_agent_costs(agent_id: Optional[str] = None) -> None:
    """
    Delete cost records for an agent or all agents.

    Args:
        agent_id: Agent ID to delete costs for, or None to delete all costs
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        if agent_id:
            await cursor.execute(
                "DELETE FROM agent_metrics WHERE agent_id = ?",
                (agent_id,)
            )
        else:
            await cursor.execute("DELETE FROM agent_metrics")

        await conn.commit()

    except Exception as e:
        await conn.rollback()
        raise Exception(f"Error deleting agent costs: {str(e)}")
    finally:
        await conn.close()
