from typing import List, AsyncGenerator, Optional
import logging

logger = logging.getLogger(__name__)


class LLMStreamingHandler:
    """
    Streams tokens directly from OpenAI LLM client.
    No response generator, no SSE formatting.
    """

    def __init__(self, llm_client):
        self._client = llm_client

    async def stream(
        self,
        query: str,
        chat_history: List = None,
        retriever=None,
        tenant_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        top_k: int = 5,
        llm_provider: Optional[str] = None,
        embedding_provider: Optional[str] = None,
        embedding_model: Optional[str] = None,
        llm_routing: Optional[bool] = None,
        model_name: Optional[str] = None,
        agent_base_prompt: Optional[str] = None,
        include_summary: bool = True,
        include_followup: bool = True,
  ) -> AsyncGenerator[str, None]:
        """
        Stream response tokens.

        Yields:
            raw text tokens
        """
        try:
            async for token in self._client.stream(
                query=query,
                chat_history=chat_history,
                retriever=retriever,
                tenant_id=tenant_id,
                agent_id=agent_id,
                top_k=top_k,
                llm_provider=llm_provider,
                embedding_provider=embedding_provider,
                embedding_model=embedding_model,
                llm_routing=llm_routing,
                model_name=model_name,
                agent_base_prompt=agent_base_prompt,
                include_summary=include_summary,
                include_followup=include_followup,
            ):
                yield token

        except Exception as e:
            logger.exception("LLMStreamingHandler.stream failed")
            raise e
    
    def get_last_sources_data(self) -> list:
        """
        Get sources_data from the last stream call.
        Returns empty list if no sources were retrieved.
        """
        return self._client.get_last_sources_data()