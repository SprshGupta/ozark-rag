class Semantic_QueryNormalizer:

    async def normalize(self, query: str) -> str:
        """
        Docstring for normalize
        In this we perform basic normalization such as trimming whitespace.
        in future we extend this to include semantic rewriting LLM calls.
        """
        if not query:
            return ""

        normalized = query.strip()
        normalized = " ".join(normalized.split())

        return normalized
