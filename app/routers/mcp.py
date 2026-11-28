import logging

from fastapi import APIRouter, HTTPException

from app.schemas.mcp import MCPChatRequest, MCPChatResponse
from app.services.mcp.client import process_chat, tools_to_dicts
from app.services.mcp.server import mcp_server

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/mcp", tags=["mcp"])


@router.get("/tools", summary="List MCP Tools")
async def list_mcp_tools():
    """List all available MCP tools."""
    tools = await mcp_server.list_tools()
    return tools_to_dicts(tools)


@router.post("/chat", response_model=MCPChatResponse, summary="MCP Chat")
async def mcp_chat(request: MCPChatRequest):
    """Send a natural language query. The LLM decides which MCP tool to call and returns a formatted response."""
    try:
        result = await process_chat(
            query=request.query,
            mcp_server=mcp_server,
            tenant_id=request.tenant_id,
        )
    except Exception as e:
        logger.error(f"MCP chat failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return MCPChatResponse(**result)
