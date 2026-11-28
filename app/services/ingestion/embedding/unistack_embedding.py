# app/services/ingestion/embedding/unistack_embedding.py
from typing import Optional, List
from openai import OpenAI
from app.config.config import UniStackConfig, EmbeddingConfig
from app.utils.logger_utils import logger
from app.utils.base_utils import resolve_api_key
from .open_ai_embedding import OpenAIEmbedding


class UniStackEmbedding(OpenAIEmbedding):
    PROXY_BASE_URL = UniStackConfig.PROXY_BASE_URL
    PROXY_API_KEY = UniStackConfig.PROXY_API_KEY
    DEFAULT_EMBEDDING_MODEL = UniStackConfig.DEFAULT_EMBEDDING_MODEL

    def __init__(self, api_key: Optional[str] = None):
        logger.info("Initializing UniStackEmbedding")
        api_key = api_key or self.PROXY_API_KEY
        # Initialize parent with base OpenAI model for tokenizer compatibility
        # (intellirag-text-embedding-3-small shares the same token limits)
        super().__init__(
            api_key=api_key,
            model_name="text-embedding-3-small",
        )
        # Override client to route through UniStack proxy
        self.client = OpenAI(api_key=api_key, base_url=self.PROXY_BASE_URL) if api_key else None
        # Override model name to the UniStack-specific model
        self.model_name = self.DEFAULT_EMBEDDING_MODEL
        logger.info(f"✓ UniStackEmbedding initialized (model: {self.model_name}, proxy: {self.PROXY_BASE_URL})")

    async def embed_texts(
        self,
        texts: List[str],
        max_concurrency: Optional[int] = None,
        tenant_id: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> List[List[float]]:
        resolved_key = resolve_api_key(EmbeddingConfig.Provider.UNISTACK, tenant_id=tenant_id)
        if resolved_key and resolved_key != self._api_key:
            self.client = OpenAI(api_key=resolved_key, base_url=self.PROXY_BASE_URL)
            self._api_key = resolved_key
        # Pass tenant_id=None so the parent doesn't re-resolve with the OPENAI provider,
        # overwriting the proxy client we just set above.
        return await super().embed_texts(texts, max_concurrency=max_concurrency, tenant_id=None, model_name=model_name)
