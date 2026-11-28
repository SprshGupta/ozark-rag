from .schema import RAG_TOOL_SCHEMA
from .rag import retrieve_documents


class Tools:
    """Tools class for managing function calling tools."""

    @staticmethod
    def convert_tool_schema(tool_schema: dict, provider: str = "openai") -> dict:
        """
        Convert tool schema into the provider-specific format.
        - openai (responses): {"type":"function","name":...,"parameters":...}
        - llama (chat completions): {"type":"function","function": {...}}
        """
        normalized_provider = (provider or "openai").lower()
        if normalized_provider == "llama":
            return {
                "type": "function",
                "strict": tool_schema.get("strict", True),
                "function": {
                    "name": tool_schema.get("name"),
                    "description": tool_schema.get("description"),
                    "parameters": tool_schema.get("parameters", {}),
                },
            }
        return tool_schema
    
    @staticmethod
    def get_tools(provider: str = "openai"):
        """Returns list of available tool schemas for a provider."""
        return [Tools.convert_tool_schema(RAG_TOOL_SCHEMA, provider=provider)]
    
    @staticmethod
    def get_tool(tool_name: str):
        """Returns schema for a specific tool by name."""
        tools = {
            "retrieve_documents": retrieve_documents
        }
        return tools.get(tool_name)
