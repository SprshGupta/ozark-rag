# app/services/llm/unistackclient.py
from openai import OpenAI
from typing import Optional
from app.config.config import UniStackConfig, LLMConfig
from app.utils.base_utils import resolve_api_key
from app.utils.logger_utils import logger
from .openai_client import OpenAILLMClient


class UniStackLLMClient(OpenAILLMClient):
    PROXY_BASE_URL = UniStackConfig.PROXY_BASE_URL
    PROXY_API_KEY = UniStackConfig.PROXY_API_KEY
    DEFAULT_LLM_MODEL = UniStackConfig.DEFAULT_LLM_MODEL

    def __init__(self, api_key: str = None):
        super().__init__()
        self._init_api_key = api_key

    def _make_client(self, tenant_id: Optional[str] = None) -> OpenAI:
        api_key = (
            resolve_api_key(LLMConfig.Provider.UNISTACK, tenant_id=tenant_id)
            or self._init_api_key
            or self.PROXY_API_KEY
        )
        return OpenAI(api_key=api_key, base_url=self.PROXY_BASE_URL)

    async def generate(self, query, chat_history=None, retriever=None, tenant_id=None,
                       agent_id=None, top_k=5, embedding_provider=None, embedding_model=None,
                       model_name=None, override_system_prompt=None, agent_base_prompt=None,
                       include_summary=True, include_followup=True):
        return await super().generate(
            query=query, chat_history=chat_history, retriever=retriever,
            tenant_id=tenant_id, agent_id=agent_id, top_k=top_k,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            model_name=model_name or self.DEFAULT_LLM_MODEL,
            override_system_prompt=override_system_prompt, agent_base_prompt=agent_base_prompt,
            include_summary=include_summary, include_followup=include_followup,
        )

    async def stream(self, query, chat_history=None, retriever=None, tenant_id=None,
                     agent_id=None, top_k=5, embedding_provider=None, embedding_model=None,
                     model_name=None, agent_base_prompt=None,
                     include_summary=True, include_followup=True):
        resolved_model = model_name or self.DEFAULT_LLM_MODEL
        logger.info(f"[UNISTACK] stream called | model={resolved_model} | proxy={self.PROXY_BASE_URL}")
        async for token in super().stream(
            query=query, chat_history=chat_history, retriever=retriever,
            tenant_id=tenant_id, agent_id=agent_id, top_k=top_k,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            model_name=resolved_model,
            agent_base_prompt=agent_base_prompt,
            include_summary=include_summary, include_followup=include_followup,
        ):
            yield token
