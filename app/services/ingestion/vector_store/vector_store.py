from typing import Dict, Optional, List, Awaitable, Union
import inspect
from .chroma_db import ChromaDBStore
from .pinecone_db import PineconeDBStore
from .couchbase_db import CouchBaseDBStore
from typing import List, Optional, Dict, Any
from app.utils.logger_utils import logger


class VectorStore:
    """
    Unified Vector Store facade (mirrors Embedding pattern).
    Default provider: ChromaDB.
    Switchable at runtime via set_provider().
    """

    def __init__(
        self,
        provider: Optional[Union[ChromaDBStore, PineconeDBStore, CouchBaseDBStore]] = None,
        chroma_store: Optional[ChromaDBStore] = None,
        pinecone_store: Optional[PineconeDBStore] = None,
        couchbase_store: Optional[CouchBaseDBStore] = None,
    ):
        """
        Initialize vector store facade with a specific provider.

        Args:
            provider: Active store provider instance (ChromaDB, Pinecone, Couchbase, etc.)
            chroma_store/pinecone_store/couchbase_store: Optional prebuilt providers
        """
        # Backward compatibility: keep optional explicit providers
        if provider is not None:
            self._provider = provider
        else:
            self._provider = chroma_store or self._init_chroma()

        # Hold references in case callers want to switch quickly
        self._chroma = chroma_store or (self._provider if isinstance(self._provider, ChromaDBStore) else None)
        self._pinecone = pinecone_store
        self._couchbase = couchbase_store

        if self._provider is None:
            raise NotImplementedError("No vector store provider configured.")

    def set_provider(self, provider: Union[ChromaDBStore, PineconeDBStore, CouchBaseDBStore]) -> None:
        """Switch to a different vector store provider at runtime."""
        self._provider = provider

    def get_provider(self) -> Union[ChromaDBStore, PineconeDBStore, CouchBaseDBStore]:
        """Return the currently active vector store provider."""
        return self._provider

    def _init_chroma(self) -> Optional[ChromaDBStore]:
        try:
            logger.info("Auto-configuring ChromaDB store")
            return ChromaDBStore()
        except Exception as e:
            logger.warning(f"ChromaDB not configured: {e}")
            return None

    async def _maybe_await(self, value: Awaitable):
        """Await coroutine results; return plain values unchanged."""
        return await value if inspect.isawaitable(value) else value

    # -------------------------
    # Provider-agnostic methods
    # -------------------------
    async def upsert(
        self,
        collection_name: str,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]]
    ) -> None:
        if not hasattr(self._provider, "upsert"):
            raise NotImplementedError("Active vector store does not implement upsert()")
        return await self._maybe_await(
            self._provider.upsert(
                collection_name=collection_name,
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        )

    async def delete_by_metadata(
        self,
        collection_name: str,
        metadata_filter: Dict[str, Any]
    ) -> int:
        if not hasattr(self._provider, "delete_by_metadata"):
            raise NotImplementedError("Active vector store does not implement delete_by_metadata()")
        return await self._maybe_await(
            self._provider.delete_by_metadata(
                collection_name=collection_name,
                metadata_filter=metadata_filter,
            )
        )

    def query(
        self,
        collection_name: str,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if not hasattr(self._provider, "query"):
            raise NotImplementedError("Active vector store does not implement query()")
        return self._provider.query(
            collection_name=collection_name,
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters,
        )

    def count(self) -> int:
        if not hasattr(self._provider, "count"):
            raise NotImplementedError("Active vector store does not implement count()")
        return self._provider.count()

    def rename_collection(self, new_name: str) -> None:
        if not hasattr(self._provider, "rename_collection"):
            raise NotImplementedError("Active vector store does not implement rename_collection()")
        return self._provider.rename_collection(new_name)

    def bulk_update_metadata(
        self,
        rename_fields: Optional[Dict[str, str]] = None,
        update_fields: Optional[Dict[str, Any]] = None,
        add_fields: Optional[Dict[str, Any]] = None,
        batch_size: int = 256
    ) -> None:
        if not hasattr(self._provider, "bulk_update_metadata"):
            raise NotImplementedError("Active vector store does not implement bulk_update_metadata()")
        return self._provider.bulk_update_metadata(
            rename_fields=rename_fields,
            update_fields=update_fields,
            add_fields=add_fields,
            batch_size=batch_size,
        )

    def list_collections(self) -> List[str]:
        if not hasattr(self._provider, "list_collections"):
            raise NotImplementedError("Active vector store does not implement list_collections()")
        return self._provider.list_collections()

    def get_all_documents(self, collection_name: str) -> Dict[str, Any]:
        if not hasattr(self._provider, "get_all_documents"):
            raise NotImplementedError("Active vector store does not implement get_all_documents()")
        return self._provider.get_all_documents(collection_name)

    def delete_collection(self, collection_name: str) -> bool:
        if not hasattr(self._provider, "delete_collection"):
            raise NotImplementedError("Active vector store does not implement delete_collection()")
        return self._provider.delete_collection(collection_name)

    def delete_documents_by_ids(self, collection_name: str, ids: List[str]) -> int:
        if not hasattr(self._provider, "delete_documents_by_ids"):
            raise NotImplementedError("Active vector store does not implement delete_documents_by_ids()")
        return self._provider.delete_documents_by_ids(collection_name, ids)

    def heartbeat(self) -> bool:
        if not hasattr(self._provider, "heartbeat"):
            raise NotImplementedError("Active vector store does not implement heartbeat()")
        return self._provider.heartbeat()