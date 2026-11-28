# app/services/llm/llama_client.py
from typing import Optional, Dict, Any, AsyncGenerator, List
import json
import os
import httpx

from app.config.config import LLMConfig
from app.utils.logger_utils import logger
from app.utils.base_utils import resolve_llama_url
from app.utils.prompt_utils import elevate_system_prompt

from app.services.metrics.cost_calculator import track_agent_query_cost
from .tools.tools import Tools
from .prompts.prompts import Prompts


class LlamaLLMClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: Optional[float] = None,
    ):
        self.base_url = base_url or os.getenv(
            "LLAMA_BASE_URL",
            "http://154.201.127.0:5000/v1/chat/completions",
        )
        self.model = model or os.getenv("LLAMA_MODEL", "self-hosted")
        self.timeout_s = timeout_s or float(os.getenv("LLAMA_TIMEOUT_S", "120"))
        self.api_key = os.getenv("LLAMA_API_KEY")
        self._last_sources_data = []
        self.prompts = Prompts().get_prompts(provider="llama")
        self.base_system_prompt = self.prompts["base_system_prompt"]
        self.language_prompt = self.prompts["language_prompt"]
        self.citation_instructions_template = self.prompts["citation_instructions_template"]
        self.chart_prompt = self.prompts["chart_prompt"]
        self.summary_prompt = self.prompts["summary_prompt"]
        self.follow_up_questions_prompt = self.prompts["follow_up_questions_prompt"]
        self.tools_prompt = self.prompts["tools_prompt"]

    @staticmethod
    def _flatten_messages(messages: List[Dict[str, Any]]) -> str:
        """Flatten a messages payload into a single string for token counting.

        Joins the text content from every message (system, user, assistant, tool)
        so that cost tracking reflects the full LLM input rather than just the
        bare user query.
        """
        parts = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str) and content:
                parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(item.get("text", ""))
            # Include serialised tool-call arguments (they count against input tokens)
            for tc in msg.get("tool_calls") or []:
                args = tc.get("function", {}).get("arguments", "")
                if args:
                    parts.append(args)
        return "\n".join(parts)

    @staticmethod
    def _resolve_model_name(model_name: Optional[str]) -> Optional[str]:
        """Map friendly model names to provider-specific names (e.g. llama-3.3-70b-instruct → self-hosted)."""
        if model_name:
            return LLMConfig.MetaLlamaModelMap.MODEL_NAME_MAP.get(model_name, model_name)
        return model_name

    def _get_base_url(self, tenant_id: Optional[str] = None) -> str:
        return resolve_llama_url(tenant_id) or self.base_url

    def _build_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_system_prompt(self, context_count: int, include_tools: bool = True, agent_base_prompt: Optional[str] = None, include_summary: bool = True, include_followup: bool = True) -> str:
        citation_instructions = self.citation_instructions_template.format(context_count=context_count)
        full_base_prompt = elevate_system_prompt("llama", agent_base_prompt) if agent_base_prompt else self.base_system_prompt
        _prompts = Prompts().get_prompts(provider="llama", include_summary=include_summary, include_followup=include_followup)
        prompt_parts = [
            full_base_prompt,
            self.language_prompt,
            citation_instructions,
            self.chart_prompt,
        ]
        if _prompts["summary_prompt"]:
            prompt_parts.append(_prompts["summary_prompt"])
        if _prompts["follow_up_questions_prompt"]:
            prompt_parts.append(_prompts["follow_up_questions_prompt"])
        if include_tools:
            prompt_parts.append(self.tools_prompt)
        return "\n".join(prompt_parts)

    @staticmethod
    def _replace_system_message(
        messages: List[Dict[str, Any]],
        system_prompt: str,
    ) -> List[Dict[str, Any]]:
        if messages and messages[0].get("role") == "system":
            messages = messages[1:]
        return [{"role": "system", "content": system_prompt}] + messages

    def _build_messages(
        self,
        query: str,
        chat_history: list = None,
        system_prompt: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if chat_history:
            for msg in chat_history:
                if isinstance(msg, dict):
                    role = msg.get("role")
                    content = msg.get("content")
                else:
                    role = msg.role
                    content = msg.content
                if role and content is not None:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": query})
        return messages

    async def _handle_tool_calls(
        self,
        messages: List[Dict[str, Any]],
        tool_calls: List[Dict[str, Any]],
        base_url: str,
        input_text: str = "",
        default_query: Optional[str] = None,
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
    ) -> Dict[str, Any]:
        sources_data: List[Dict[str, Any]] = []
        tool_outputs: List[Dict[str, Any]] = []
        context_count = 0

        for tool_call in tool_calls:
            function_payload = tool_call.get("function", {})
            tool_name = function_payload.get("name")
            arguments_str = function_payload.get("arguments", "{}")
            try:
                arguments = json.loads(arguments_str) if isinstance(arguments_str, str) else arguments_str
            except json.JSONDecodeError:
                arguments = {}

            if tool_name == "retrieve_documents" and retriever and tenant_id and agent_id:
                tool_func = Tools.get_tool(tool_name)
                tool_result = await tool_func(
                    query=arguments.get("query") or default_query or "",
                    retriever=retriever,
                    tenant_id=tenant_id,
                    agent_id=agent_id,
                    top_k=top_k,
                    embedding_provider=embedding_provider,
                    embedding_model=embedding_model,
                )
                sources_data = tool_result.get("sources_data", [])
                formatted_contexts = tool_result.get("contexts", [])
                context_count = len(formatted_contexts)

                # Only send contexts to the LLM — sources_data is UI metadata
                # and would bloat the payload beyond the model's context limit
                tool_outputs.append({
                    "role": "tool",
                    "tool_call_id": tool_call.get("id"),
                    "name": tool_name,
                    "content": "\n\n".join(formatted_contexts),
                })

        if not tool_outputs:
            self._last_sources_data = []
            return {"answer": "", "sources_data": [], "input_text": input_text, "output_text": ""}

        updated_system_prompt = self._build_system_prompt(
            context_count=context_count,
            include_tools=False,
            agent_base_prompt=agent_base_prompt,
            include_summary=include_summary,
            include_followup=include_followup,
        )
        updated_messages = self._replace_system_message(messages, updated_system_prompt)
        followup_messages = updated_messages + [{"role": "assistant", "tool_calls": tool_calls}] + tool_outputs
        payload = {
            "model": model_name or self.model,
            "stream": False,
            "messages": followup_messages,
            "tools": Tools.get_tools(provider="llama"),
        }
        logger.info(f"LlamaLLMClient.generate Payload: {payload}")

        input_text += self._flatten_messages(followup_messages) + "\n"
        input_text += json.dumps(payload.get("tools", [])) + "\n"
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            response = await client.post(base_url, headers=self._build_headers(), json=payload)
            response.raise_for_status()
            data = response.json()

        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        output_text = content or ""
        self._last_sources_data = sources_data
        return {
            "answer": content,
            "sources_data": sources_data,
            "input_text": input_text,
            "output_text": output_text,
        }

    async def _stream_tool_followup(
        self,
        messages: List[Dict[str, Any]],
        tool_calls: List[Dict[str, Any]],
        base_url: str,
        input_accumulator: List[str],
        default_query: Optional[str] = None,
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
    ) -> AsyncGenerator[str, None]:
        sources_data: List[Dict[str, Any]] = []
        tool_outputs: List[Dict[str, Any]] = []
        context_count = 0

        for tool_call in tool_calls:
            function_payload = tool_call.get("function", {})
            tool_name = function_payload.get("name")
            arguments_str = function_payload.get("arguments", "{}")
            try:
                arguments = json.loads(arguments_str) if isinstance(arguments_str, str) else arguments_str
            except json.JSONDecodeError:
                arguments = {}

            if tool_name == "retrieve_documents" and retriever and tenant_id and agent_id:
                tool_func = Tools.get_tool(tool_name)
                tool_result = await tool_func(
                    query=arguments.get("query") or default_query or "",
                    retriever=retriever,
                    tenant_id=tenant_id,
                    agent_id=agent_id,
                    top_k=top_k,
                    embedding_provider=embedding_provider,
                    embedding_model=embedding_model,
                )
                sources_data = tool_result.get("sources_data", [])
                formatted_contexts = tool_result.get("contexts", [])
                context_count = len(formatted_contexts)

                # Only send contexts to the LLM — sources_data is UI metadata
                # and would bloat the payload beyond the model's context limit
                tool_outputs.append({
                    "role": "tool",
                    "tool_call_id": tool_call.get("id"),
                    "name": tool_name,
                    "content": "\n\n".join(formatted_contexts),
                })

        if not tool_outputs:
            self._last_sources_data = []
            return

        updated_system_prompt = self._build_system_prompt(
            context_count=context_count,
            include_tools=False,
            agent_base_prompt=agent_base_prompt,
            include_summary=include_summary,
            include_followup=include_followup,
        )
        updated_messages = self._replace_system_message(messages, updated_system_prompt)
        followup_messages = updated_messages + [{"role": "assistant", "tool_calls": tool_calls}] + tool_outputs
        payload = {
            "model": model_name or self.model,
            "stream": True,
            "messages": followup_messages,
        }

        input_accumulator[0] += self._flatten_messages(followup_messages) + "\n"
        input_accumulator[0] += json.dumps(payload.get("tools", [])) + "\n"
        logger.info(f"[LLAMA FOLLOWUP] tool_calls={json.dumps(tool_calls)}")
        logger.info(f"[LLAMA FOLLOWUP] tool_outputs={json.dumps(tool_outputs)}")
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            async with client.stream(
                "POST",
                base_url,
                headers=self._build_headers(),
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    logger.error(f"[LLAMA FOLLOWUP] {response.status_code} error body: {body.decode()}")
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:"):].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield content

        self._last_sources_data = sources_data

    async def generate(
        self,
        query: str,
        chat_history: list = None,
        retriever=None,
        tenant_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        top_k: int = 5,
        embedding_provider: Optional[str] = None,
        embedding_model: Optional[str] = None,
        model_name: Optional[str] = None,
        override_system_prompt: Optional[str] = None,
        agent_base_prompt: Optional[str] = None,
        include_summary: bool = True,
        include_followup: bool = True,
    ) -> Dict[str, Any]:
        resolved_model_name = self._resolve_model_name(model_name)
        base_url = self._get_base_url(tenant_id)

        system_prompt = override_system_prompt or self._build_system_prompt(context_count=0, include_tools=True, agent_base_prompt=agent_base_prompt, include_summary=include_summary, include_followup=include_followup)
        

        
        messages = self._build_messages(
            query=query,
            chat_history=chat_history,
            system_prompt=system_prompt,
        )
        payload: Dict[str, Any] = {
            "model": resolved_model_name,
            "stream": False,
            "messages": messages,
            "tools": Tools.get_tools(provider="llama"),
        }
        if retriever and tenant_id and agent_id:
            payload["tool_choice"] = {
                "type": "function",
                "function": {"name": "retrieve_documents"},
            }

        input_text = self._flatten_messages(messages) + "\n"
        input_text += json.dumps(payload.get("tools", [])) + "\n"
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            response = await client.post(base_url, headers=self._build_headers(), json=payload)
            response.raise_for_status()
            data = response.json()

        message = data.get("choices", [{}])[0].get("message", {})
        tool_calls = message.get("tool_calls") or []

        if tool_calls and retriever and tenant_id and agent_id:
            result = await self._handle_tool_calls(
                messages=messages,
                tool_calls=tool_calls,
                base_url=base_url,
                input_text=input_text,
                default_query=query,
                retriever=retriever,
                tenant_id=tenant_id,
                agent_id=agent_id,
                top_k=top_k,
                embedding_provider=embedding_provider,
                embedding_model=embedding_model,
                model_name=resolved_model_name,
                agent_base_prompt=agent_base_prompt,
                include_summary=include_summary,
                include_followup=include_followup,
            )
            if agent_id:
                await track_agent_query_cost(
                    agent_id=agent_id,
                    model=model_name or self.model,
                    input_query=result.get("input_text", ""),
                    output_answer=result.get("output_text", ""),
                    tenant_id=tenant_id,
                    num_of_api_calls=2,
                )
            return result

        answer = message.get("content", "") or ""
        if agent_id:
            await track_agent_query_cost(
                agent_id=agent_id,
                model=model_name or self.model,
                input_query=input_text,
                output_answer=answer,
                tenant_id=tenant_id,
                num_of_api_calls=1,
            )
        self._last_sources_data = []
        return {
            "answer": answer,
            "sources_data": [],
        }

    async def stream(
        self,
        query: str,
        chat_history: list = None,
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
    ) -> AsyncGenerator[str, None]:
        resolved_model_name = self._resolve_model_name(model_name)
        base_url = self._get_base_url(tenant_id)

        system_prompt = self._build_system_prompt(context_count=0, include_tools=True, agent_base_prompt=agent_base_prompt, include_summary=include_summary, include_followup=include_followup)

        messages = self._build_messages(
            query=query,
            chat_history=chat_history,
            system_prompt=system_prompt,
        )
        payload: Dict[str, Any] = {
            "model": resolved_model_name,
            "stream": True,
            "messages": messages,
            "tools": Tools.get_tools(provider="llama"),
        }
        if retriever and tenant_id and agent_id:
            payload["tool_choice"] = {
                "type": "function",
                "function": {"name": "retrieve_documents"},
            }

        tool_calls_by_index: Dict[int, Dict[str, Any]] = {}

        full_response: List[str] = []

        input_text = self._flatten_messages(messages) + "\n"
        input_text += json.dumps(payload.get("tools", [])) + "\n"
        
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            async with client.stream(
                "POST",
                base_url,
                headers=self._build_headers(),
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:"):].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk.get("choices", [])
                    if not choices:
                        continue

                    delta = choices[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        full_response.append(content)
                        yield content

                    tool_calls = delta.get("tool_calls") or []
                    for tool_call in tool_calls:
                        index = tool_call.get("index", 0)
                        existing = tool_calls_by_index.setdefault(
                            index,
                            {
                                "id": tool_call.get("id"),
                                "type": tool_call.get("type"),
                                "function": {"name": None, "arguments": ""},
                            },
                        )

                        function_payload = tool_call.get("function", {})
                        if "name" in function_payload:
                            existing["function"]["name"] = function_payload["name"]
                        if "arguments" in function_payload:
                            existing["function"]["arguments"] += function_payload["arguments"]

        tool_calls = [tool_calls_by_index[i] for i in sorted(tool_calls_by_index)]
        num_api_calls = 1
        if tool_calls and retriever and tenant_id and agent_id:
            num_api_calls = 2
            input_accumulator = [input_text]
            async for token in self._stream_tool_followup(
                messages=messages,
                tool_calls=tool_calls,
                base_url=base_url,
                input_accumulator=input_accumulator,
                default_query=query,
                retriever=retriever,
                tenant_id=tenant_id,
                agent_id=agent_id,
                top_k=top_k,
                embedding_provider=embedding_provider,
                embedding_model=embedding_model,
                model_name=resolved_model_name,
                agent_base_prompt=agent_base_prompt,
                include_summary=include_summary,
                include_followup=include_followup,
            ):
                full_response.append(token)
                yield token
            input_text = input_accumulator[0]
        else:
            self._last_sources_data = []

        if agent_id:
            await track_agent_query_cost(
                agent_id=agent_id,
                model=model_name or self.model,
                input_query=input_text,
                output_answer="".join(full_response),
                tenant_id=tenant_id,
                num_of_api_calls=num_api_calls,
            )

    def get_last_sources_data(self) -> list:
        return self._last_sources_data