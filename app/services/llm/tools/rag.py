# app/services/llm/tools/rag.py
"""
RAG tool implementation for retrieving documents from the knowledge base.
"""
import json
from typing import List, Dict, Optional
from app.utils.storage.storage import Storage


async def retrieve_documents(
    query: str,
    retriever,
    tenant_id: str,
    agent_id: str,
    top_k: int = 5,
    embedding_provider: Optional[str] = None,
    embedding_model: Optional[str] = None,
) -> Dict:
    """
    Retrieve documents from the RAG knowledge base.

    Args:
        query: The search query
        retriever: Retriever instance
        tenant_id: Tenant ID
        agent_id: Agent ID
        top_k: Number of documents to retrieve
        embedding_provider: Embedding provider

    Returns:
        Dictionary with 'contexts' (list of formatted context strings) and 'sources_data' (list of source metadata)
    """
    try:
        # Build collection name
        collection_name = f"{tenant_id}_{agent_id}"

        # Retrieve documents
        retrieved_results = await retriever.retrieve(
            collection_name=collection_name,
            query=query,
            agent_id=agent_id,
            k=top_k,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            tenant_id=tenant_id,
        )
        
        # Format contexts for the LLM (numbered labels: Context 1:, Context 2:, etc.)
        formatted_contexts = []
        sources_data = []
        
        for i, doc in enumerate(retrieved_results, start=1):
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            distance = doc.get("distance", 0)
            
            # Format context with label
            formatted_context = f"Context {i}:\n{content}"
            formatted_contexts.append(formatted_context)
            
            # Build sources data
            source = Storage.Aws.presign_url(metadata.get("source", "Unknown"))
            is_url = source.startswith("http://") or source.startswith("https://")
            source_type = "url" if is_url else ("pdf" if source.lower().endswith(".pdf") else "document")

            source_dict = {
                "citation_number": i,
                "text": content,
                "text_preview": content[:200] + "..." if len(content) > 200 else content,
                "source": source,
                "source_type": source_type,
                "metadata": metadata,
                "page": metadata.get("page"),
                "chunk_id": metadata.get("chunk_id") or metadata.get("id"),
                "relevance": 1.0 - distance if "distance" in doc else None,
                "distance": distance
            }

            # Add clickable URL field if it's a web URL
            if is_url:
                source_dict["url"] = source
            
            sources_data.append(source_dict)
            
        return {
            "contexts": formatted_contexts,
            "sources_data": sources_data
        }
    
    except Exception as e:
        # Return empty results on error
        return {
            "contexts": [],
            "sources_data": []
        }

