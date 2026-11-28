from typing import Optional

from .semantic_similarity_re_ranking import Semantic_ReRanker


class ReRanker:
    """Facade for re-ranking results.

    Small wrapper that allows injecting a custom ReRanker for tests.
    """

    def __init__(self, reranker: Optional[Semantic_ReRanker] = None):
        self._reranker = reranker or Semantic_ReRanker()

    async def rerank(self, query: str, results: list, top_k: int = 5):
        return await self._reranker.rerank(query, results, top_k=top_k)