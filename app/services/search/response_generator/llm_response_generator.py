from typing import AsyncGenerator, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class LLMResponseGenerator:
    """
    Facade over OpenAILLMClient.
    Responsible for prompt shaping & response generation.
    """

    def __init__(self, llm_client):
        self._client = llm_client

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
        llm_routing: Optional[bool] = None,
        agent_base_prompt: Optional[str] = None,
        include_summary: bool = True,
        include_followup: bool = True,
    ) -> Dict[str, Any]:
        try:
            result = await self._client.generate(
                query=query,
                chat_history=chat_history,
                retriever=retriever,
                tenant_id=tenant_id,
                agent_id=agent_id,
                top_k=top_k,
                llm_provider=llm_provider,
                embedding_provider=embedding_provider,
                llm_routing=llm_routing,
                agent_base_prompt=agent_base_prompt,
                include_summary=include_summary,
                include_followup=include_followup,
            )
            
            return result

        except Exception as e:
            logger.exception("LLMResponseGenerator.generate failed")
            raise e
