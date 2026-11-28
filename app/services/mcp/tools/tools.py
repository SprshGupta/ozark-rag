import logging
import os

from app.utils.logger_utils import LOG_FILE

logger = logging.getLogger("mcp-server")


def register_tools(server):
    """Register all MCP tools on the given FastMCP server instance."""

    @server.tool()
    def ping() -> str:
        """Just for testing."""
        logger.info("ping")
        return "pong"

    # SECURITY: get_logs tool disabled. It returned the ENTIRE application log file over the
    # MCP endpoint (/mcp) with no authentication, exposing anything logged (request data, errors,
    # internal details). Re-enable only behind authentication and with secrets scrubbed from logs.
    # @server.tool()
    # def get_logs() -> str:
    #     """Retrieve all application logs."""
    #     if not os.path.exists(LOG_FILE):
    #         return "No log file found."
    #
    #     with open(LOG_FILE, "r") as f:
    #         content = f.read().rstrip()
    #
    #     return content if content else "No logs found."
