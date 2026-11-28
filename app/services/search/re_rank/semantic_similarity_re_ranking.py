class Semantic_ReRanker:

    async def rerank(self, query: str, results: list, top_k: int = 5):
        if not results:
            return []

        sorted_results = sorted(
            results,
            key=lambda x: x.get("score", 0),
            reverse=True
        )

        return sorted_results[:top_k]
