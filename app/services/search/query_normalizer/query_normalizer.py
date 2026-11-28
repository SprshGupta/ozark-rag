from typing import Optional
from .semantic_rewriting_normalizer import Semantic_QueryNormalizer


class QueryNormalizer:
    """Facade that wires a QueryNormalizer and exposes a simple API.

    Mirrors the ingestion facades' pattern: accept an injectable implementation
    for testing, otherwise create a default instance.
    """

    def __init__(self, normalizer: Optional[Semantic_QueryNormalizer] = None):
        self._normalizer = normalizer or Semantic_QueryNormalizer()

    async def normalize(self, query: str) -> str:
        return await self._normalizer.normalize(query)