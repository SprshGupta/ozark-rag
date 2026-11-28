# app/services/llm/tools.py
"""
Tool definitions for OpenAI Responses API function calling.
Based on: https://platform.openai.com/docs/guides/function-calling
"""

RAG_TOOL_SCHEMA = {
    "type": "function",
    "name": "retrieve_documents",
    "description": "Retrieves relevant documents from the RAG (Retrieval-Augmented Generation) knowledge base for the given user query.",
    "strict": True,  # Enforce matching the schema exactly
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The user query to search the RAG knowledge base"
            }
        },
        "required": ["query"],
        "additionalProperties": False
    }
}

