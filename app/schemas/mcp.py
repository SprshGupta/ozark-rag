from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class MCPChatRequest(BaseModel):
    query: str
    tenant_id: Optional[str] = None


class MCPChatResponse(BaseModel):
    query: str
    response: str
    tool_used: Optional[str] = None
    tool_arguments: Optional[Dict[str, Any]] = None
    tool_result: Optional[str] = None
