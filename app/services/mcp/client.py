import asyncio
import json
import logging
import os
from typing import Any, Dict, List, Optional

from openai import OpenAI

from app.utils.base_utils import resolve_api_key

logger = logging.getLogger(__name__)

# ---------------------------
# CONFIG
# ---------------------------
AI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.2")


# ---------------------------
# Helpers
# ---------------------------
def tools_to_dicts(tools) -> List[Dict[str, Any]]:
    """Convert MCP Tool objects (or plain dicts) to plain dicts."""
    result = []
    for t in tools:
        if isinstance(t, dict):
            result.append(t)
        else:
            d = {"name": t.name, "description": t.description or ""}
            if hasattr(t, "inputSchema") and t.inputSchema:
                schema = t.inputSchema
                d["inputSchema"] = schema.model_dump() if hasattr(schema, "model_dump") else schema
            result.append(d)
    return result


def build_system_prompt(tools: List[Dict[str, Any]]) -> str:
    """Build a system prompt that tells the AI about available tools."""
    tool_descriptions = []
    for t in tools:
        input_schema = t.get("inputSchema", {})
        if hasattr(input_schema, "model_dump"):
            input_schema = input_schema.model_dump()
        params = input_schema.get("properties", {})
        required = input_schema.get("required", [])
        param_strs = []
        for pname, pinfo in params.items():
            req = " (required)" if pname in required else " (optional)"
            desc = pinfo.get("description", "")
            param_strs.append(f"    - {pname}: {pinfo.get('type', 'any')}{req} {desc}")
        params_text = "\n".join(param_strs) if param_strs else "    (no parameters)"
        name = t["name"] if isinstance(t, dict) else t.name
        description = t.get("description", "") if isinstance(t, dict) else (t.description or "")
        tool_descriptions.append(f"  {name}: {description}\n{params_text}")

    tool_list = "\n".join(tool_descriptions)

    return f"""You are a tool-only assistant. You MUST call a tool for EVERY request. You must NEVER compute, calculate, or answer anything yourself.

Available tools:

{tool_list}

STRICT RULES:
1. For EVERY user request that matches a tool, respond with ONLY this JSON (no extra text):
   {{"tool": "<tool_name>", "arguments": {{...}}}}
2. If no tool can handle the request, respond with ONLY this text:
   Sorry, I don't have a tool that can handle this request.
3. NEVER answer from your own knowledge. ALWAYS use a tool."""


def ask_ai(messages: List[Dict[str, str]], tenant_id: Optional[str] = None) -> str:
    """Send messages to the AI and get a response."""
    client = OpenAI(api_key=resolve_api_key("openai", tenant_id))
    response = client.chat.completions.create(
        model=AI_MODEL,
        messages=messages,
    )
    return response.choices[0].message.content.strip()


def parse_tool_call(response_text: str) -> dict | None:
    """Try to parse a tool call JSON from the AI response. Returns dict or None."""
    try:
        parsed = json.loads(response_text)
        if isinstance(parsed, dict) and "tool" in parsed:
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    return None


def extract_tool_result_text(tool_result) -> str:
    """Extract plain text from an MCP tool result (handles dicts, lists, ContentBlocks)."""
    if isinstance(tool_result, dict):
        return str(tool_result)
    elif isinstance(tool_result, (list, tuple)):
        parts = []
        for item in tool_result:
            if hasattr(item, "text"):
                parts.append(item.text)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(tool_result)


async def process_chat(
    query: str,
    mcp_server,
    chat_history: Optional[List[Dict[str, str]]] = None,
    tenant_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Process a natural language chat query using LLM + MCP tools.

    This is the core logic used by the HTTP endpoint. It:
    1. Lists available MCP tools
    2. Asks the LLM which tool to call
    3. Calls the tool in-process via mcp_server.call_tool()
    4. Asks the LLM to format a natural language response

    Returns a dict with: query, response, tool_used, tool_arguments, tool_result
    """
    tools = await mcp_server.list_tools()
    tool_dicts = tools_to_dicts(tools)
    system_prompt = build_system_prompt(tool_dicts)

    # Build conversation
    conversation = [{"role": "system", "content": system_prompt}]
    if chat_history:
        conversation.extend(chat_history)
    conversation.append({"role": "user", "content": query})

    # Ask LLM which tool to call
    ai_response = await asyncio.to_thread(ask_ai, conversation, tenant_id)

    tool_call = parse_tool_call(ai_response)

    if tool_call:
        tool_name = tool_call["tool"]
        tool_args = tool_call.get("arguments", {})

        # Call MCP tool in-process
        tool_result = await mcp_server.call_tool(tool_name, tool_args)
        result_text = extract_tool_result_text(tool_result)

        # Ask LLM to formulate a natural language response
        conversation.append({"role": "assistant", "content": ai_response})
        conversation.append({
            "role": "system",
            "content": f"The tool '{tool_name}' returned this result: {result_text}\n\n"
                       "Now respond to the user in plain natural language. Do NOT return JSON. "
                       "Just give a friendly answer using the result above."
        })
        final_response = await asyncio.to_thread(ask_ai, conversation, tenant_id)

        # Safety net: if AI still returns JSON, use raw tool result
        if parse_tool_call(final_response):
            final_response = result_text

        return {
            "query": query,
            "response": final_response,
            "tool_used": tool_name,
            "tool_arguments": tool_args,
            "tool_result": result_text,
        }
    else:
        return {
            "query": query,
            "response": ai_response,
        }
