from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class VectorStoreRetriever:
    """
    Simplified retriever that directly uses AgentVectorStore.
    Use this if you want minimal abstraction over your vector store.
    """

    def __init__(self, vector_store):
        """
        Args:
            vector_store: AgentVectorStore instance
        """
        self.vector_store = vector_store
        logger.info("VectorStoreRetriever initialized")

    def search(
            self,
            query: str,
            embedding: List[float],
            agent_id: str,
            k: int = 5
    ) -> List[Dict]:
        """
        Direct search with embedding

        Args:
            query: Query text
            embedding: Pre-computed embedding
            agent_id: Agent ID
            k: Top k results

        Returns:
            Search results
        """
        return self.vector_store.search(
            query=query,
            embedding=embedding,
            agent_id=agent_id,
            k=k
        )


from email.mime import text
import logging
from typing import Optional, Dict, Any


logger = logging.getLogger(__name__)


class SemanticRetriever:

    def __init__(self, embedding, vector_store):
        self.embedding = embedding
        self.vector_store = vector_store

    def _build_chroma_filters(self, filters: dict | None):
        if not filters:
            return None

        if len(filters) == 1:
            return filters

        return {
            "$and": [{k: v} for k, v in filters.items()]
        }


    async def retrieve(self, query: str, top_k: int = 5,filters: Optional[Dict[str, Any]] = None):
        if not query:
            return []

        try:
            # 1. Generate query embedding
            # query_embedding = await self.embedding_facade.embed_with_openai(
            #     [query]
            # )[0]
            embeddings, _ = await self.embedding.embed([query])
            query_embedding = embeddings[0]

            # Query filter
            chroma_filters = self._build_chroma_filters(filters)

            # 2. Query vector store
            results = self.vector_store.query(
                query_embedding=query_embedding,
                top_k=top_k,
                filters=chroma_filters
            )

            return results

        except Exception as e:
            logger.error(
                f"Failed during vector retrieval: {str(e)}",
                exc_info=True
            )
            raise
