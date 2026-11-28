# Tools are registered via register_tools() called by MCPServer.__init__
from app.services.mcp.tools.tools import register_tools

__all__ = ["register_tools"]
