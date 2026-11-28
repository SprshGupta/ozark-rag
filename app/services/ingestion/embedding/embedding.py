from typing import Optional, Union, List
from app.config.config import EmbeddingConfig, LLMConfig
from .open_ai_embedding import OpenAIEmbedding
from .bge_embedding import BGEEmbedding
from .groq_embedding import GroqEmbedding
from .snowflake_embedding import SnowflakeEmbedding
from .unistack_embedding import UniStackEmbedding
from app.utils.logger_utils import logger


class Embedding:
    """
    Unified Embedding Facade for multi-provider embedding support.
    
    Provides a single, consistent interface regardless of which embedding provider
    is being used (OpenAI, Snowflake, Groq, etc.).
    
    Usage:
        # Default: OpenAI
        embedding = Embedding()
        embeddings = await embedding.embed(["text1", "text2"])
        
        # Switch to Snowflake
        embedding = Embedding(provider=SnowflakeEmbedding(...))
        embeddings = await embedding.embed(["text1", "text2"])
        
        # Switch to BGE
        embedding = Embedding(provider=BGEEmbedding())
        embeddings = await embedding.embed(["text1", "text2"])
        
        # Switch provider at runtime
        embedding.set_provider(GroqEmbedding(...))
        embeddings = await embedding.embed(["text1", "text2"])
    """

    def __init__(
        self,
        provider: Optional[Union[str, OpenAIEmbedding, UniStackEmbedding, SnowflakeEmbedding, GroqEmbedding, BGEEmbedding]] = None,
    ):
        """
        Initialize Embedding facade with a specific provider.

        Args:
            provider: Embedding provider instance (OpenAI, Snowflake, Groq, etc.)
                     If None, defaults to OpenAI
        """
        logger.info("=" * 50)
        logger.info("Initializing Embedding facade")
        
        self.set_provider(provider)
        
        logger.info("Embedding facade initialization complete")
        logger.info("=" * 50)

    def set_provider(
        self,
        provider: Optional[
            Union[str, OpenAIEmbedding, UniStackEmbedding, SnowflakeEmbedding, GroqEmbedding, BGEEmbedding]
        ],
    ) -> None:
        """
        Switch to a different embedding provider at runtime.
        
        Args:
            provider: New embedding provider instance
            
        Example:
            embedding = Embedding()  # Uses OpenAI by default
            embedding.set_provider(SnowflakeEmbedding(...))  # Switch to Snowflake
            embeddings = await embedding.embed(["text"])  # Now uses Snowflake
        """
        if isinstance(provider, str):
            provider = provider.strip().lower()
            if not provider:
                provider = None
            elif provider not in (
                EmbeddingConfig.Provider.OPENAI,
                EmbeddingConfig.Provider.BGE,
                EmbeddingConfig.Provider.UNISTACK,
            ):
                logger.warning(
                    "Unknown embedding provider '%s'. Falling back to OpenAI.",
                    provider,
                )
                provider = None

        if provider is None or provider == EmbeddingConfig.Provider.OPENAI:
            openai_api_key = LLMConfig.OpenAI.API_KEY
            if not openai_api_key:
                                 # No global key — tenant-specific keys from the credentials table
                # will be resolved per-request inside OpenAIEmbedding.embed_texts(tenant_id=...).

                logger.warning(
                    "OPENAI_API_KEY not set; tenant-specific keys from the credentials table "
                    "will be used at embed time."
                )
            try:
                self._provider = OpenAIEmbedding(
                    api_key=openai_api_key,
                    model_name="text-embedding-3-small"
                )
                logger.info("✓ OpenAI embedding provider initialized (model: text-embedding-3-small)")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI provider: {e}", exc_info=True)
                raise
        elif provider == EmbeddingConfig.Provider.BGE:
            try:
                self._provider = BGEEmbedding()
                logger.info("✓ BGE embedding provider initialized (model: BAAI/bge-large-en-v1.5)")
            except Exception as e:
                logger.error(f"Failed to initialize BGE provider: {e}", exc_info=True)
                raise
        elif provider == EmbeddingConfig.Provider.UNISTACK:
            try:
                self._provider = UniStackEmbedding()
                logger.info("✓ UniStack embedding provider initialized (model: intellirag-text-embedding-3-small)")
            except Exception as e:
                logger.error(f"Failed to initialize UniStack embedding provider: {e}", exc_info=True)
                raise
        else:
            self._provider = provider
            logger.info(f"✓ Embedding provider switched to: {type(provider).__name__}")

    def get_provider(
        self,
        provider: Optional[
            Union[str, OpenAIEmbedding, UniStackEmbedding, SnowflakeEmbedding, GroqEmbedding, BGEEmbedding]
        ] = None,
    ) -> Union[OpenAIEmbedding, UniStackEmbedding, SnowflakeEmbedding, GroqEmbedding, BGEEmbedding]:
        """Get the currently active embedding provider, optionally overriding."""
        if isinstance(provider, str) and not provider.strip():
            provider = None
        if provider is not None:
            self.set_provider(provider)
        return self._provider

    async def embed(
        self,
        texts: List[str],
        embedding_provider: Optional[
            Union[str, OpenAIEmbedding, UniStackEmbedding, SnowflakeEmbedding, GroqEmbedding, BGEEmbedding]
        ] = None,
        tenant_id: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> tuple[List[List[float]], int]:
        """
        Embed texts using the configured provider.

        This is the unified method - always call this regardless of the provider.
        The appropriate provider's embed_texts() method is called internally.

        Args:
            texts: List of text strings to embed
            embedding_provider: Embedding provider

        Returns:
            Tuple of (embedding vectors, number of API requests made)

        Example:
            embedding = Embedding()
            embeddings, num_requests = await embedding.embed(["Hello world", "Good morning"])
            # embeddings = [[0.1, 0.2, ...], [0.15, 0.25, ...]]
        """
        if not texts:
            logger.warning("Empty text list provided to embed()")
            return [], 0

        try:
            provider = self.get_provider(embedding_provider)
            logger.info(f"Embedding {len(texts)} texts using {type(provider).__name__}")
            result = await provider.embed_texts(texts, tenant_id=tenant_id, model_name=model_name)
            # OpenAI returns (embeddings, num_batches); other providers return just embeddings
            if isinstance(result, tuple):
                embeddings, num_requests = result
            else:
                embeddings, num_requests = result, 1
            logger.info(f"✓ Received {len(embeddings)} embeddings")
            return embeddings, num_requests
        except Exception as e:
            logger.error(f"Embedding failed: {type(e).__name__}: {str(e)}", exc_info=True)
            raise
