from typing import List, Dict, Any, Optional
import logging
from .fixed_size_chunking import FixedSizeChunking
from .semantic_chunking import SemanticChunking
from .recursive_chunking import RecursiveChunking

logger = logging.getLogger(__name__)


class Chunking:
    def __init__(
        self,
        fixed_size_chunking: Optional[FixedSizeChunking] = None,
        semantic_chunking: Optional[SemanticChunking] = None,
        recursive_chunking: Optional[RecursiveChunking] = None
    ):
        logger.info("=" * 50)
        logger.info("Initializing Chunking facade")

        self._fixed_size = fixed_size_chunking or FixedSizeChunking()
        self._semantic = semantic_chunking
        self._recursive = recursive_chunking or RecursiveChunking()

        logger.info("Chunking facade initialization complete")
        logger.info("=" * 50)

    async def chunk_with_fixed_size(
        self,
        text: str,
        source: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        logger.info("Running fixed-size chunking")
        return self._fixed_size.chunk_text(
            text=text,
            source=source,
            metadata=metadata
        )

    def chunk_with_semantic(
        self,
        text: str,
        source: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        if not self._semantic:
            raise NotImplementedError(
                "Semantic chunking provider is not configured yet."
            )
        return self._semantic.chunk_text(
            text=text,
            source=source,
            metadata=metadata
        )

    async def chunk_with_recursive(
        self,
        text: str,
        source: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        if not self._recursive:
            raise NotImplementedError(
                "Recursive chunking provider is not configured yet."
            )
        return await self._recursive.chunk_text(
            text=text,
            source=source,
            metadata=metadata
        )
