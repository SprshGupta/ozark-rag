# app/services/llm/openai_client.py
from openai import OpenAI
import os
import asyncio
import json
from typing import Optional, Dict, Any

from app.config.config import LLMConfig
from app.utils.base_utils import resolve_api_key
from app.utils.prompt_utils import elevate_system_prompt
from app.services.metrics.cost_calculator import track_agent_query_cost_from_tokens
from .tools.tools import Tools
from .prompts.prompts import Prompts


class OpenAILLMClient:
    def __init__(self):
        self.tools = Tools.get_tools()
        self._last_sources_data = []  # Store sources_data from last stream call
        self.prompts = Prompts().get_prompts(provider="openai")
        self.base_system_prompt = self.prompts["base_system_prompt"]
        self.language_prompt = self.prompts["language_prompt"]
        self.citation_instructions_template = self.prompts["citation_instructions_template"]
        self.chart_prompt = self.prompts["chart_prompt"]
        self.summary_prompt = self.prompts["summary_prompt"]
        self.follow_up_questions_prompt = self.prompts["follow_up_questions_prompt"]
        self.tools_prompt = self.prompts["tools_prompt"]
        # System prompt will be built dynamically with context count
        self.query_with_context = self.prompts["query_with_context"]

    def _make_client(self, tenant_id: Optional[str] = None) -> OpenAI:
        api_key = resolve_api_key(LLMConfig.Provider.OPENAI, tenant_id=tenant_id) or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")
        return OpenAI(api_key=api_key)

    async def generate(
        self,
        query: str,
        chat_history: list[dict] = None,
        retriever=None,
        tenant_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        top_k: int = 5,
        embedding_provider: Optional[str] = None,
        model_name: Optional[str] = None,
        override_system_prompt: Optional[str] = None,
        agent_base_prompt: Optional[str] = None,
        include_summary: bool = True,
        include_followup: bool = True,
    ) -> Dict[str, Any]:
        num_api_calls = 0
        total_input_tokens = 0
        total_output_tokens = 0
        client = self._make_client(tenant_id)
        full_base_prompt = elevate_system_prompt("openai", agent_base_prompt) or self.base_system_prompt
        # No context provided - model will use tool calls if needed
        query_prompt = query
        context_count = 0
        citation_instructions = self.citation_instructions_template.format(context_count=0)

        # Use override if provided (e.g. non-RAG tasks like starter question generation),
        # otherwise build the full RAG system prompt.
        if override_system_prompt:
            instructions = override_system_prompt
        else:
            _prompts = Prompts().get_prompts(provider="openai", include_summary=include_summary, include_followup=include_followup)
            _summary_p = _prompts["summary_prompt"]
            _followup_p = _prompts["follow_up_questions_prompt"]
            instructions = (
                full_base_prompt + "\n" +
                self.language_prompt + "\n" +
                citation_instructions + "\n" +
                self.chart_prompt + "\n" +
                (_summary_p + "\n" if _summary_p else "") +
                (_followup_p + "\n" if _followup_p else "") +
                self.tools_prompt
            )
        # Build input array: chat history (if provided), then user query
        # Note: System prompt goes in instructions parameter, not in input
        input_items = []
        
        # Add chat history if provided
        if chat_history:
            for msg in chat_history:
                if isinstance(msg, dict):
                    role = msg.get("role")
                    content = msg.get("content")
                    # Convert "system" role to "developer" role for Responses API
                    if role == "system":
                        role = "developer"
                    input_items.append({"role": role, "content": content})
                else:
                    # Handle Pydantic model
                    role = msg.role
                    if role == "system":
                        role = "developer"
                    input_items.append({"role": role, "content": msg.content})
        
        input_items.append({"role": "user", "content": query_prompt})

        # Run blocking OpenAI call in a thread
        resolved_model = model_name or "gpt-5.2"
        response = await asyncio.to_thread(
            client.responses.create,
            model=resolved_model,
            input=input_items,
            instructions=instructions,
            tools=self.tools
        )
        num_api_calls += 1
        first_usage = getattr(response, "usage", None)
        if first_usage:
            total_input_tokens += getattr(first_usage, "input_tokens", 0)
            total_output_tokens += getattr(first_usage, "output_tokens", 0)

        # Check for tool calls in the response
        tool_calls = []
        sources_data = []
        
        if hasattr(response, 'output') and response.output:
            for item in response.output:
                item_type = getattr(item, 'type', None) if hasattr(item, 'type') else (item.get('type') if isinstance(item, dict) else None)
                if item_type == 'function_call':
                    tool_calls.append(item)
                    input_items.append(item)
                else:
                    content = None
                    if hasattr(item, 'content'):
                        content = getattr(item, 'content', None)
                    elif isinstance(item, dict):
                        content = item.get('content')
                    if content is not None or (not hasattr(item, 'content') and 'content' not in (item if isinstance(item, dict) else {})):
                        input_items.append(item)

        # Execute tool calls if any
        if tool_calls and retriever and tenant_id and agent_id:
            for tool_call in tool_calls:
                # Extract tool call info
                if hasattr(tool_call, 'name'):
                    tool_name = tool_call.name
                    call_id = getattr(tool_call, 'call_id', None) or getattr(tool_call, 'id', None)
                    arguments_str = getattr(tool_call, 'arguments', None) or '{}'
                elif isinstance(tool_call, dict):
                    tool_name = tool_call.get('name')
                    call_id = tool_call.get('call_id') or tool_call.get('id')
                    arguments_str = tool_call.get('arguments', '{}')
                else:
                    continue
                
                if tool_name == 'retrieve_documents':
                    # Extract arguments
                    if isinstance(arguments_str, str):
                        arguments = json.loads(arguments_str)
                    else:
                        arguments = arguments_str
                    
                    # Execute RAG tool
                    tool_func = Tools.get_tool('retrieve_documents')
                    tool_result = await tool_func(
                        query=arguments.get('query', query),
                        retriever=retriever,
                        tenant_id=tenant_id,
                        agent_id=agent_id,
                        top_k=top_k,
                        embedding_provider=embedding_provider,
                    )
                    
                    # Get sources_data from tool result
                    sources_data = tool_result.get('sources_data', [])
                    
                    # Format retrieved contexts
                    formatted_contexts = tool_result.get('contexts', [])
                    
                    # Update context count for citation instructions
                    context_count = len(formatted_contexts)
                    citation_instructions = self.citation_instructions_template.format(context_count=context_count)
                    updated_instructions = (
                        full_base_prompt + "\n" +
                        self.language_prompt + "\n" +
                        citation_instructions + "\n" +
                        self.chart_prompt + "\n" +
                        (_summary_p + "\n" if _summary_p else "") +
                        (_followup_p + "\n" if _followup_p else "")
                    )

                    # Add function_call_output (not role: "tool")
                    # Based on reference: use type "function_call_output" with call_id and output
                    input_items.append({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps({
                            "contexts": formatted_contexts,
                            "sources_data": sources_data
                        })
                    })

                    # Make a second call with the tool results
                    response = await asyncio.to_thread(
                        client.responses.create,
                        model=resolved_model,
                        input=input_items,
                        instructions=updated_instructions,
                        tools=self.tools,
                    )
                    num_api_calls += 1
                    second_usage = getattr(response, "usage", None)
                    if second_usage:
                        total_input_tokens += getattr(second_usage, "input_tokens", 0)
                        total_output_tokens += getattr(second_usage, "output_tokens", 0)

        # Extract content from Responses API response
        # Use output_text if available, otherwise extract from output items
        content = ""
        if hasattr(response, 'output_text') and response.output_text:
            content = response.output_text.strip()
        else:
            # Fallback: extract from output items
            content_parts = []
            if hasattr(response, 'output') and response.output:
                for item in response.output:
                    if hasattr(item, 'content') and item.content:
                        content_parts.append(item.content)
                    elif isinstance(item, dict) and 'content' in item:
                        content_parts.append(item['content'])
            content = "".join(content_parts).strip() if content_parts else ""

        if agent_id and (total_input_tokens or total_output_tokens):
            await track_agent_query_cost_from_tokens(
                agent_id=agent_id,
                model=resolved_model,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                tenant_id=tenant_id,
                num_of_api_calls=num_api_calls,
            )

        return {
            "answer": content,
            "sources_data": sources_data
        }
    

    async def stream(
        self,
        query: str,
        chat_history: list[dict] = None,
        retriever=None,
        tenant_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        top_k: int = 5,
        embedding_provider: Optional[str] = None,
        embedding_model: Optional[str] = None,
        model_name: Optional[str] = None,
        agent_base_prompt: Optional[str] = None,
        include_summary: bool = True,
        include_followup: bool = True,
    ):
        num_api_calls = 0
        total_input_tokens = 0
        total_output_tokens = 0
        client = self._make_client(tenant_id)
        full_base_prompt = elevate_system_prompt("openai", agent_base_prompt) or self.base_system_prompt
        # No context provided - model will use tool calls if needed
        query_prompt = query
        context_count = 0
        citation_instructions = self.citation_instructions_template.format(context_count=0)
        
        # Build instructions with tools prompt if retriever is available and answer not in history
        _prompts = Prompts().get_prompts(provider="openai", include_summary=include_summary, include_followup=include_followup)
        _summary_p = _prompts["summary_prompt"]
        _followup_p = _prompts["follow_up_questions_prompt"]
        instructions = (
            full_base_prompt + "\n" +
            self.language_prompt + "\n" +
            citation_instructions + "\n" +
            self.chart_prompt + "\n" +
            (_summary_p + "\n" if _summary_p else "") +
            (_followup_p + "\n" if _followup_p else "") +
            self.tools_prompt
        )

        # Build input array: chat history (if provided), then user query
        # Note: System prompt goes in instructions parameter, not in input
        input_items = []
        
        # Add chat history if provided
        if chat_history:
            for msg in chat_history:
                if isinstance(msg, dict):
                    role = msg.get("role")
                    content = msg.get("content")
                    # Convert "system" role to "developer" role for Responses API
                    if role == "system":
                        role = "developer"
                    input_items.append({"role": role, "content": content})
                else:
                    # Handle Pydantic model
                    role = msg.role
                    if role == "system":
                        role = "developer"
                    input_items.append({"role": role, "content": msg.content})
        
        input_items.append({"role": "user", "content": query_prompt})

        # Reset sources_data for this stream call
        self._last_sources_data = []
        resolved_model = model_name or "gpt-5.2"

        # Only check for tool calls if we have retriever/tenant_id/agent_id
        # Otherwise, stream directly
        if retriever and tenant_id and agent_id:
            # First, make a non-streaming call to check for tool calls
            response = await asyncio.to_thread(
                client.responses.create,
                model=resolved_model,
                input=input_items,
                instructions=instructions,
                tools=self.tools
            )
            num_api_calls += 1
            first_usage = getattr(response, "usage", None)
            if first_usage:
                total_input_tokens += getattr(first_usage, "input_tokens", 0)
                total_output_tokens += getattr(first_usage, "output_tokens", 0)

            # Check for tool calls in the response
            tool_calls = []
            sources_data = []
            
            if hasattr(response, 'output') and response.output:
                for item in response.output:
                    item_type = getattr(item, 'type', None) if hasattr(item, 'type') else (item.get('type') if isinstance(item, dict) else None)
                    if item_type == 'function_call':
                        tool_calls.append(item)
                        input_items.append(item)
                    else:
                        content = None
                        if hasattr(item, 'content'):
                            content = getattr(item, 'content', None)
                        elif isinstance(item, dict):
                            content = item.get('content')
                        if content is not None or (not hasattr(item, 'content') and 'content' not in (item if isinstance(item, dict) else {})):
                            input_items.append(item)
            
            # Execute tool calls if any
            if tool_calls:
                for tool_call in tool_calls:
                    # Extract tool call info
                    if hasattr(tool_call, 'name'):
                        tool_name = tool_call.name
                        call_id = getattr(tool_call, 'call_id', None) or getattr(tool_call, 'id', None)
                        arguments_str = getattr(tool_call, 'arguments', None) or '{}'
                    elif isinstance(tool_call, dict):
                        tool_name = tool_call.get('name')
                        call_id = tool_call.get('call_id') or tool_call.get('id')
                        arguments_str = tool_call.get('arguments', '{}')
                    else:
                        continue
                    
                    if tool_name == 'retrieve_documents':
                        # Extract arguments
                        if isinstance(arguments_str, str):
                            arguments = json.loads(arguments_str)
                        else:
                            arguments = arguments_str
                        
                        # Execute RAG tool
                        tool_func = Tools.get_tool('retrieve_documents')
                        tool_result = await tool_func(
                            query=arguments.get('query', query),
                            retriever=retriever,
                            tenant_id=tenant_id,
                            agent_id=agent_id,
                            top_k=top_k,
                            embedding_provider=embedding_provider,
                            embedding_model=embedding_model,
                        )
                        
                        # Get sources_data from tool result
                        sources_data = tool_result.get('sources_data', [])
                        # Store sources_data in instance for later retrieval
                        self._last_sources_data = sources_data
                        
                        # Format retrieved contexts
                        formatted_contexts = tool_result.get('contexts', [])
                        
                        # Update context count for citation instructions
                        context_count = len(formatted_contexts)
                        citation_instructions = self.citation_instructions_template.format(context_count=context_count)
                        updated_instructions = (
                            full_base_prompt + "\n" +
                            self.language_prompt + "\n" +
                            citation_instructions + "\n" +
                            self.chart_prompt + "\n" +
                            (_summary_p + "\n" if _summary_p else "") +
                            (_followup_p + "\n" if _followup_p else "")
                        )
                        
                        # Add function_call_output (not role: "tool")
                        input_items.append({
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": json.dumps({
                                "contexts": formatted_contexts,
                                "sources_data": sources_data
                            })
                        })
                        
                        # Now make a streaming call with the tool results
                        def _stream():
                            nonlocal num_api_calls
                            num_api_calls+=1
                            return client.responses.create(
                                model=resolved_model,
                                input=input_items,
                                instructions=updated_instructions,
                                tools=self.tools,
                                stream=True,
                            )
                        
                        stream = await asyncio.to_thread(_stream)
                    else:
                        # Unknown tool - stream the original response
                        # Extract content from the response
                        content = ""
                        if hasattr(response, 'output_text') and response.output_text:
                            content = response.output_text
                        else:
                            content_parts = []
                            if hasattr(response, 'output') and response.output:
                                for item in response.output:
                                    if hasattr(item, 'content') and item.content:
                                        content_parts.append(item.content)
                                    elif isinstance(item, dict) and 'content' in item:
                                        content_parts.append(item['content'])
                            content = "".join(content_parts) if content_parts else ""
                        
                        # Yield the content as a single chunk (since we already have the full response)
                        if content:
                            yield content
                        if agent_id and (total_input_tokens or total_output_tokens):
                            await track_agent_query_cost_from_tokens(
                                agent_id=agent_id,
                                model=resolved_model,
                                input_tokens=total_input_tokens,
                                output_tokens=total_output_tokens,
                                tenant_id=tenant_id,
                                num_of_api_calls=num_api_calls,
                            )
                        return
            else:
                # No tool calls - make a streaming call
                def _stream():
                    nonlocal num_api_calls
                    num_api_calls+=1
                    return client.responses.create(
                        model=resolved_model,
                        input=input_items,
                        instructions=instructions,
                        tools=self.tools,
                        stream=True,
                    )
                
                stream = await asyncio.to_thread(_stream)
        else:
            # No retriever/tenant_id/agent_id - stream directly without checking for tool calls
            def _stream():
                nonlocal num_api_calls
                num_api_calls+=1
                return client.responses.create(
                    model=resolved_model,
                    input=input_items,
                    instructions=instructions,
                    tools=self.tools,
                    stream=True,
            )

            stream = await asyncio.to_thread(_stream)

        # Handle Responses API streaming format
        # Based on: https://platform.openai.com/docs/guides/streaming-responses
        for event in stream:
            # Get event type to determine how to process it
            event_type = getattr(event, "type", None)
            
            # Handle text output delta events - these contain the incremental text chunks
            if event_type == "response.output_text.delta":
                delta = getattr(event, "delta", None)
                if delta:
                    # delta is the incremental text portion
                    yield delta
            
            # Handle output text done event (optional - for finalization if needed)
            elif event_type == "response.output_text.done":
                # Text output is complete, continue to next event
                continue
            
            # Handle response completion
            elif event_type == "response.completed":
                # Response is fully complete, break from loop
                stream_usage = getattr(event.response, "usage", None)
                if stream_usage:
                    total_input_tokens += getattr(stream_usage, "input_tokens", 0)
                    total_output_tokens += getattr(stream_usage, "output_tokens", 0)
                break
            
            # Handle errors
            elif event_type in ("error", "response.failed"):
                error_msg = getattr(event, "error", "Unknown streaming error")
                raise RuntimeError(f"OpenAI streaming error: {error_msg}")
        
        if agent_id and (total_input_tokens or total_output_tokens):
            await track_agent_query_cost_from_tokens(
                agent_id=agent_id,
                model=resolved_model,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                tenant_id=tenant_id,
                num_of_api_calls=num_api_calls,
            )
    
    def get_last_sources_data(self) -> list:
        """
        Get sources_data from the last stream call.
        Returns empty list if no sources were retrieved.
        """
        return self._last_sources_data.copy() if self._last_sources_data else []

