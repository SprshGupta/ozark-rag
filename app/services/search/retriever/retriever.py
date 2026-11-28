from typing import List, Dict, Optional
import logging

from app.services.metrics.cost_calculator import track_agent_embedding_cost

logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieves relevant documents from ChromaDB vector store.
    Uses embedding-based similarity search with distance filtering.
    """

    def __init__(
            self,
            vector_store,
            embedding_manager,
            similarity_threshold: float = 2.0
    ):
        """
        Initialize retriever

        Args:
            vector_store: AgentVectorStore instance
            embedding_manager: EmbeddingManager instance
            similarity_threshold: Distance threshold (lower = more similar)
        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        self.similarity_threshold = similarity_threshold

        logger.info(f"DocumentRetriever initialized with threshold={similarity_threshold}")

    async def retrieve(
            self,
            collection_name: str,
            query: str,
            agent_id: str,
            k: int = 5,
            embedding_provider: Optional[str] = None,
            embedding_model: Optional[str] = None,
            tenant_id: Optional[str] = None,
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query

        This is the EXACT logic from your main.py:
        1. Reset vector store connection
        2. Force refresh agent collection
        3. Generate query embedding
        4. Search ChromaDB
        5. Filter by similarity threshold

        Args:
            query: Search query
            agent_id: Agent ID for filtering
            k: Number of documents to retrieve
            embedding_provider: Embedding provider
        Returns:
            List of relevant documents with text, metadata, distance
        """
        try:
            # Step 1: Reset vector store connection
            # self.vector_store.reset_connection()

            # # Step 2: Force refresh agent collection
            # self.vector_store.force_refresh_agent_collection(agent_id)

            # Step 3: Generate query embedding
            logger.info(f"Generating embedding for query: '{query}'")
            

            embeddings, batches = await self.embedding_manager.embed([query], embedding_provider=embedding_provider, tenant_id=tenant_id, model_name=embedding_model)
            query_embedding = embeddings[0]

            await track_agent_embedding_cost(
                agent_id=agent_id,
                embedding_model=embedding_model or "",
                embedding_provider=embedding_provider or "",
                text=query,
                tenant_id=tenant_id,
                num_of_api_calls=batches,
            )
            logger.info("*"*50)
            logger.info(f"Generated embedding of length {len(query_embedding)}")

            # query_embedding = await self.embedding_manager.embed_with_openai([query])[0]
            # logger.info(f"Generated {len(query_embedding)}-dimensional embedding")

            # Step 4: Search ChromaDB
            logger.info(f"Searching for top {k} documents for agent {agent_id}")
            all_docs = self.vector_store.query(
                collection_name=collection_name,
                query_embedding=query_embedding,
                top_k=k
            )

            logger.info(f"Retrieved {len(all_docs.get('documents', []))} documents from vector store")
            logger.info(f"Raw results: {all_docs}")
            logger.info(f"type of all_docs: {type(all_docs)}")

            # Step 5: Filter by similarity threshold (distance < 2.0)
            documents = all_docs.get("documents", [[]])[0]
            metadatas = all_docs.get("metadatas", [[]])[0]
            distances = all_docs.get("distances", [[]])[0]

            relevant_docs = []

            for doc, meta, dist in zip(documents, metadatas, distances):
                if dist < self.similarity_threshold:
                    relevant_docs.append({
                        "content": doc,
                        "metadata": meta,
                        "distance": dist
                    })


            # Log results
            sources = [doc.get('metadata', {}).get('source', 'unknown') for doc in relevant_docs]
            distances = [f"{doc.get('distance', 0):.3f}" for doc in relevant_docs]
            logger.info(f"Found {len(relevant_docs)} relevant documents for agent {agent_id}")
            logger.info(f"Sources: {sources}")
            logger.info(f"Distances: {distances}")

            return relevant_docs

        except Exception as e:
            logger.error(f"Error during retrieval: {e}")
            raise