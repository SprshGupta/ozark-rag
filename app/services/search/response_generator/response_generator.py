from typing import List, AsyncGenerator, Optional, Dict, Any
import logging
from .llm_response_generator import LLMResponseGenerator
from .llm_streaming_response_generator import LLMStreamingHandler    
logger = logging.getLogger(__name__)

class ResponseGenerator:
    def __init__(
        self,
        llm_generator: LLMResponseGenerator,
        llm_streamer: Optional[LLMStreamingHandler] = None,
    ):
        self._llm = llm_generator
        self._llm_streamer = llm_streamer

    # ---------------------------------------------------------
    # Non-streaming response
    # ---------------------------------------------------------

    async def generate_with_llm(
        self,
        query: str,
        chat_history: List = None,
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
        return await self._llm.generate(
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

    # ---------------------------------------------------------
    # Streaming response
    # ---------------------------------------------------------

    async def stream_with_llm(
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
        if not self._llm_streamer:
            raise NotImplementedError("OpenAI streaming handler not configured")

        async for token in self._llm_streamer.stream(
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
    
    def get_last_sources_data(self) -> list:
        """
        Get sources_data from the last stream call.
        Returns empty list if no sources were retrieved or streaming handler not configured.
        """
        if not self._llm_streamer:
            return []
        return self._llm_streamer.get_last_sources_data()