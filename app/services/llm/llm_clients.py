from typing import Optional, Dict, Any, Union
import re

from app.config.config import LLMConfig
from app.utils.logger_utils import logger
from .openai_client import OpenAILLMClient
from .llama_client import LlamaLLMClient
from .unistackclient import UniStackLLMClient


class LLMClients:
    """
    Facade for LLM interactions.
    Default provider: OpenAI
    """

    def __init__(
        self,
        provider: str = "openai"
    ):
        # Default = OpenAI, but allow override via provider or direct client
        self._default_provider = self._normalize_provider(provider)
        self._client = self._create_client(self._default_provider)
        self._last_client = None

    def _normalize_provider(self, provider: Optional[str]) -> str:
        normalized = (provider or "openai").lower()
        if normalized in ("meta-llama", "llama"):
            return LLMConfig.Provider.META_LLAMA
        if normalized == "unistack":
            return LLMConfig.Provider.UNISTACK
        return normalized

    def _create_client(self, provider: str):
        if provider == LLMConfig.Provider.OPENAI:
            return OpenAILLMClient()
        if provider == LLMConfig.Provider.META_LLAMA:
            return LlamaLLMClient()
        if provider == LLMConfig.Provider.UNISTACK:
            return UniStackLLMClient()
        raise ValueError(
            f"Unsupported LLM provider: {provider}. "
            "Supported providers: openai, meta-llama, unistack."
        )

    @staticmethod
    def _normalize_llm_routing(llm_routing: Optional[Union[bool, str]]) -> bool:
        if llm_routing is None:
            return False
        if isinstance(llm_routing, bool):
            return llm_routing
        return str(llm_routing).strip().lower() == "true"

    @staticmethod
    def _extract_complexity_label(text: str) -> Optional[str]:
        cleaned = text.strip().lower()
        if not cleaned:
            return None
        for label in ("lower", "medium", "high"):
            if re.search(rf"\b{label}\b", cleaned):
                return label
        return None

    @staticmethod
    def _heuristic_complexity(query: str) -> str:
        words = [w for w in re.split(r"\s+", query.strip()) if w]
        word_count = len(words)
        if word_count <= 6:
            return "lower"
        if word_count <= 14:
            return "medium"
        return "high"

    async def evaluate_query_complexity(self, query: str, chat_history: Optional[list] = None) -> str:
        if not query or not query.strip():
            return "lower"

        llama_client = LlamaLLMClient()
        prompt = (
            "Classify the user query complexity as one of: lower, medium, high.\n"
            "Return only the label.\n"
            f"Query: {query.strip()}"
        )
        result = await llama_client.generate(query=prompt, chat_history=chat_history or [])
        answer = (result.get("answer") or "").strip().lower()
        label = self._extract_complexity_label(answer)
        if label:
            return label

        return self._heuristic_complexity(query)


    async def _get_client(
        self,
        provider: Optional[str] = None,
        llm_routing: Optional[Union[bool, str]] = None,
        query: Optional[str] = None,
        chat_history: Optional[list] = None,
    ):
        model_name = None
        if self._normalize_llm_routing(llm_routing):
            complexity = await self.evaluate_query_complexity(query or "", chat_history=chat_history)
            normalized_provider = self._normalize_provider(provider) if provider else self._default_provider
            if normalized_provider == LLMConfig.Provider.UNISTACK:
                routing_table = LLMConfig.LLMRouting.UniStack
            elif normalized_provider == LLMConfig.Provider.OPENAI:
                routing_table = LLMConfig.LLMRouting.OpenAI
            else:
                # META_LLAMA (self-hosted) has no routing tiers — skip routing
                routing_table = None

            if routing_table is not None:
                routing_config = getattr(routing_table, complexity.upper(), None)
                if routing_config:
                    provider = routing_config.get("provider", provider)
                    model_name = routing_config.get("model")

        normalized = self._normalize_provider(provider) if provider else self._default_provider
        if normalized == self._default_provider:
            return self._client, model_name
        return self._create_client(normalized), model_name

    async def generate(
        self,
        query: str,
        chat_history: list = None,
        retriever=None,
        tenant_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        top_k: int = 5,
        llm_provider: Optional[str] = None,
        embedding_provider: Optional[str] = None,
        llm_routing: Optional[Union[bool, str]] = None,
        model_name: Optional[str] = None,
        override_system_prompt: Optional[str] = None,
        agent_base_prompt: Optional[str] = None,
        include_summary: bool = True,
        include_followup: bool = True,
    ) -> Dict[str, Any]:
        client, routing_model_name = await self._get_client(
            provider=llm_provider,
            llm_routing=llm_routing,
            query=query,
            chat_history=chat_history,
        )
        self._last_client = client
        resolved_model = routing_model_name or model_name
        return await client.generate(
            query=query,
            chat_history=chat_history,
            retriever=retriever,
            tenant_id=tenant_id,
            agent_id=agent_id,
            top_k=top_k,
            embedding_provider=embedding_provider,
            model_name=resolved_model,
            override_system_prompt=override_system_prompt,
            agent_base_prompt=agent_base_prompt,
            include_summary=include_summary,
            include_followup=include_followup,
        )
    
    async def stream(
        self,
        query: str,
        chat_history: list = None,
        retriever=None,
        tenant_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        top_k: int = 5,
        llm_provider: Optional[str] = None,
        embedding_provider: Optional[str] = None,
        embedding_model: Optional[str] = None,
        llm_routing: Optional[Union[bool, str]] = None,
        model_name: Optional[str] = None,
        agent_base_prompt: Optional[str] = None,
        include_summary: bool = True,
        include_followup: bool = True,
    ):
        client, routing_model_name = await self._get_client(
            provider=llm_provider,
            llm_routing=llm_routing,
            query=query,
            chat_history=chat_history,
        )
        self._last_client = client
        resolved_model = routing_model_name or model_name
        logger.info(f"[LLMClients] stream | client={type(client).__name__} | model={resolved_model}")
        yield f"__resolved_model__:{resolved_model}"
        async for token in client.stream(
            query=query,
            chat_history=chat_history,
            retriever=retriever,
            tenant_id=tenant_id,
            agent_id=agent_id,
            top_k=top_k,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            model_name=resolved_model,
            agent_base_prompt=agent_base_prompt,
            include_summary=include_summary,
            include_followup=include_followup,
        ):
            yield token
    
    def get_last_sources_data(self) -> list:
        """
        Get sources_data from the last stream call.
        Returns empty list if no sources were retrieved.
        """
        sources_data = []
        if self._last_client and hasattr(self._last_client, "get_last_sources_data"):
            try:
                sources_data.extend(self._last_client.get_last_sources_data())
            except Exception:
                pass
        if (
            hasattr(self._client, "get_last_sources_data")
            and self._client is not self._last_client
        ):
            try:
                sources_data.extend(self._client.get_last_sources_data())
            except Exception:
                pass
        return sources_data