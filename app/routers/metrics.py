from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
import httpx
from app.config.config import Metrics
from app.services.metrics.cost_calculator import (
    get_agent_cost_detailed,
    get_agents_cost_by_tenant,
    get_ingestion_savings,
    get_retrieval_savings,
)
from app.schemas.metrics import (
    MetricsRequest,
    MetricsResponse,
    AgentMetricsData,
)
from app.utils.db.metrics import agent_metrics_tenant_id_sync

router = APIRouter(prefix="/metrics", tags=["cost"])

UNISTACK_MONITOR_BASE_URL = Metrics.Cost.UNISTACK_COST_URL


@router.post("/", response_model=None)
async def get_metrics(payload: MetricsRequest):

    """
    Unified cost metrics endpoint.

    - entity_type = "agent": returns full cost breakdown, ingestion savings,
      and retrieval savings for the given agent_id.
    - entity_type = "tenant": returns a flat cost summary for all agents.
    - provider = "unistack": proxies to the Unistack monitor API for the given agent_id.

    Payload:
        agent_id    – required when entity_type is "agent"
        tenant_id   – optional identifier for the tenant
        metric_type – must be "cost"
        entity_type – "agent" | "tenant"
        provider    – optional; if "unistack", fetches from Unistack monitor API
    """

    if payload.provider == "unistack":
        if not payload.agent_id:
            raise HTTPException(status_code=400, detail="agent_id is required when provider is 'unistack'.")
        days_to_period = {1: "daily", 7: "weekly", 30: "monthly"}
        period = days_to_period.get(payload.days, "weekly")
        url = f"{UNISTACK_MONITOR_BASE_URL}?period={period}"
        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(url, headers={"Content-Type": "application/json"}, timeout=30.0)
                response.raise_for_status()
                return JSONResponse(content=response.json(), status_code=response.status_code)
            except httpx.HTTPStatusError as e:
                raise HTTPException(status_code=e.response.status_code, detail=str(e))
            except httpx.RequestError as e:
                raise HTTPException(status_code=502, detail=f"Failed to reach Unistack monitor API: {str(e)}")

    if payload.metric_type != "cost":
        raise HTTPException(status_code=400, detail=f"Unsupported metric_type '{payload.metric_type}'. Only 'cost' is supported.")

    if payload.entity_type == "agent":
        if not payload.agent_id:
            raise HTTPException(status_code=400, detail="agent_id is required when entity_type is 'agent'.")

        agent_id = payload.agent_id

        cost = await get_agent_cost_detailed(agent_id)
        if cost is None:
            raise HTTPException(status_code=404, detail=f"No cost records found for agent '{agent_id}'.")

        ingestion_savings = await get_ingestion_savings(agent_id)
        retrieval_savings = await get_retrieval_savings(agent_id)

        return MetricsResponse(
            entity_type="agent",
            agent_id=agent_id,
            tenant_id=payload.tenant_id,
            agent_data=AgentMetricsData(
                cost=cost,
                ingestion_savings=ingestion_savings,
                retrieval_savings=retrieval_savings,
            ),
        )

    elif payload.entity_type == "tenant":
        if not payload.tenant_id:
            raise HTTPException(status_code=400, detail="tenant_id is required when entity_type is 'tenant'.")
        agents = await get_agents_cost_by_tenant(payload.tenant_id)
        return MetricsResponse(
            entity_type="tenant",
            tenant_id=payload.tenant_id,
            agents=agents,
        )

    else:
        raise HTTPException(status_code=400, detail=f"Unsupported entity_type '{payload.entity_type}'. Must be 'agent' or 'tenant'.")

@router.post("/metrics_agent_tenant_sync")
async def metrics_agent_tenant_sync():
    """
    Scan agent_metrics and update rows where tenant_id is NULL with the correct
    tenant_id from the agents table.
    """
    result = await agent_metrics_tenant_id_sync()
    return JSONResponse(content={
        "status": "ok",
        "agents_updated": result["agents_updated"],
        "rows_updated": result["rows_updated"],
    })