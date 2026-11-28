class SimplePostProcessor:

    async def process(self, answer: str, chunks: list):
        final_answer = answer.strip()

        sources = [
            {
                "id": chunk.get("id"),
                "metadata": chunk.get("metadata", {})
            }
            for chunk in chunks
        ]

        return {
            "answer": final_answer,
            "sources": sources
        }
