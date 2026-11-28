import os
from typing import List, Dict, Any, Optional
from chromadb import PersistentClient, HttpClient
from app.config.config import DBConfig
from app.utils.logger_utils import logger


class ChromaDBStore:
    def __init__(self):
        host = DBConfig.Chroma.HOST
        if host:
            # Remote Chroma server (client/server mode). HttpClient instances are
            # network clients and safe to create per-call, unlike PersistentClient
            # which is unsafe to instantiate more than once against the same path.
            port = DBConfig.Chroma.PORT
            logger.info(f"ChromaDBStore connecting to remote Chroma server at {host}:{port}")
            self.client = HttpClient(host=host, port=port)
        else:
            # Embedded on-disk Chroma (local/dev fallback).
            storage_path = DBConfig.Chroma.STORAGE_PATH
            os.makedirs(storage_path, exist_ok=True)
            logger.info(f"ChromaDBStore using embedded PersistentClient at {storage_path}")
            self.client = PersistentClient(path=storage_path)

        self._default_max_batch_size = int(os.getenv("CHROMA_MAX_BATCH_SIZE", "5000"))

    def _get_or_create_collection(self, name: str):
        try:
            return self.client.get_collection(name=name)
        except Exception:
            return self.client.create_collection(name=name)

    def heartbeat(self) -> bool:
        try:
            hb = self.client.heartbeat()
            return isinstance(hb, int) and hb > 0
        except Exception:
            return False

    async def upsert(
        self,
        collection_name: str,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]]
    ) -> None:
        self.collection = self._get_or_create_collection(collection_name)
        total = len(ids)
        if total == 0:
            return

        if not (len(embeddings) == len(documents) == len(metadatas) == total):
            raise ValueError(
                "ChromaDB upsert length mismatch: "
                f"ids={len(ids)}, embeddings={len(embeddings)}, "
                f"documents={len(documents)}, metadatas={len(metadatas)}"
            )

        max_batch_size = self._resolve_max_batch_size()
        if max_batch_size <= 0:
            max_batch_size = self._default_max_batch_size

        for start in range(0, total, max_batch_size):
            end = min(start + max_batch_size, total)
            self.collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

        if total > max_batch_size:
            logger.info(
                "ChromaDB upsert chunked: total=%s batch_size=%s",
                total,
                max_batch_size,
            )

    def query(
        self,
        collection_name: str,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        self.collection = self._get_or_create_collection(collection_name)
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filters,
            include=["documents", "metadatas", "distances"]
        )

    def _resolve_max_batch_size(self) -> int:
        # Try on client (newer Chroma)
        client = getattr(self.collection, "_client", None)
        if client:
            # Try method first
            if hasattr(client, "get_max_batch_size"):
                try:
                    return int(client.get_max_batch_size())
                except Exception:
                    pass

            # Fallback to attribute (older versions)
            if hasattr(client, "max_batch_size"):
                try:
                    return int(client.max_batch_size)
                except Exception:
                    pass

        # Fallback
        return self._default_max_batch_size

    def count(self) -> int:
        return self.collection.count()

    def rename_collection(self, new_name: str) -> None:
        self.collection.modify(name=new_name)

    def bulk_update_metadata(
        self,
        rename_fields: Optional[Dict[str, str]] = None,
        update_fields: Optional[Dict[str, Any]] = None,
        add_fields: Optional[Dict[str, Any]] = None,
        batch_size: int = 256
    ) -> None:
        rename_fields = rename_fields or {}
        update_fields = update_fields or {}
        add_fields = add_fields or {}

        total = self.collection.count()

        for offset in range(0, total, batch_size):
            batch = self.collection.get(
                include=["metadatas"],
                limit=batch_size,
                offset=offset
            )

            ids = batch["ids"]
            metas = batch["metadatas"]

            updated_metas = []
            for meta in metas:
                for old_key, new_key in rename_fields.items():
                    if old_key in meta:
                        meta[new_key] = meta.pop(old_key)

                for key, value in update_fields.items():
                    if key in meta:
                        meta[key] = value(meta) if callable(value) else value

                for key, value in add_fields.items():
                    meta[key] = value(meta) if callable(value) else value

                updated_metas.append(meta)

            self.collection.update(
                ids=ids,
                metadatas=updated_metas
            )

    async def delete_by_metadata(
        self,
        collection_name: str,
        metadata_filter: Dict[str, Any]
    ) -> int:
        """Delete documents from collection matching metadata filter. Returns number of deleted documents."""
        collection = self._get_or_create_collection(collection_name)
        
        # Get all documents matching the filter
        results = collection.get(
            where=metadata_filter,
            include=["metadatas"]
        )
        
        if not results["ids"]:
            return 0
        
        # Delete the matching documents
        collection.delete(ids=results["ids"])
        return len(results["ids"])
    
    def list_collections(self) -> List[str]:
        """List all collection names in ChromaDB"""
        try:
            collections = self.client.list_collections()
            return [col.name for col in collections]
        except Exception:
            return []
    
    def get_all_documents(self, collection_name: str) -> Dict[str, Any]:
        """Get all documents from a collection"""
        try:
            collection = self._get_or_create_collection(collection_name)
            # Note: ids are always returned by ChromaDB, so we don't include them in the include parameter
            return collection.get(include=["documents", "metadatas"])
        except Exception:
            return {"ids": [], "documents": [], "metadatas": []}
    
    def delete_collection(self, collection_name: str) -> bool:
        """Delete a collection from ChromaDB"""
        try:
            self.client.delete_collection(name=collection_name)
            return True
        except Exception:
            return False
    
    def delete_documents_by_ids(self, collection_name: str, ids: List[str]) -> int:
        """Delete documents from collection by their IDs. Returns number of deleted documents."""
        try:
            collection = self._get_or_create_collection(collection_name)
            if not ids:
                return 0
            collection.delete(ids=ids)
            return len(ids)
        except Exception:
            return 0