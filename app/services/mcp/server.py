import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path so `app.*` imports work when run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from config.config import MCPConfig

logger = logging.getLogger("mcp-server")


def _build_transport_security() -> TransportSecuritySettings:
    """Build transport security settings from environment config."""
    if not MCPConfig.DNS_REBINDING_PROTECTION:
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)

    allowed_hosts = [h.strip() for h in MCPConfig.ALLOWED_HOSTS.split(",") if h.strip()]
    allowed_origins = [o.strip() for o in MCPConfig.ALLOWED_ORIGINS.split(",") if o.strip()]

    # Provide sensible defaults when protection is enabled but no hosts specified
    if not allowed_hosts:
        allowed_hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    if not allowed_origins:
        allowed_origins = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]

    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
    )


class MCPServer:
    """
    Facade for the MCP (Model Context Protocol) server.
    Wraps FastMCP and handles tool registration.
    """

    def __init__(self, name: str = "intellirag-mcp", streamable_http_path: str = "/"):
        security = _build_transport_security()
        logger.info(f"MCP transport security: dns_rebinding_protection={security.enable_dns_rebinding_protection}")
        self._server = FastMCP(name, streamable_http_path=streamable_http_path, transport_security=security)
        self._register_tools()

    def _register_tools(self):
        """Import and register all MCP tools."""
        from app.services.mcp.tools.tools import register_tools
        register_tools(self._server)

    async def list_tools(self):
        """List all registered MCP tools."""
        return await self._server.list_tools()

    async def call_tool(self, name: str, arguments: dict = None):
        """Call a registered MCP tool by name."""
        return await self._server.call_tool(name, arguments or {})

    @property
    def session_manager(self):
        return self._server.session_manager

    def streamable_http_app(self):
        """Return the ASGI app for streamable HTTP transport."""
        return self._server.streamable_http_app()


mcp_server = MCPServer()
