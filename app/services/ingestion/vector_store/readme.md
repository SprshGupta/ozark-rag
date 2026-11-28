Vector Store Service (`vector-store/`)
=====================================

This module manages **vector index and storage operations** for the ingestion pipeline.

### Responsibilities

- Provide low‑level vector DB APIs:
  - `POST /vector/create-collection`
  - `POST /vector/upsert`
  - `POST /vector/delete`
  - `POST /vector/query`
  - `POST /vector/configure-index`
- Support multiple vector DB backends:
  - Chroma, Qdrant, Pinecone, Weaviate, etc.
- Configure index behavior:
  - Indexing algorithm (e.g. HNSW, IVF, FLAT)
  - Distance metric (cosine, dot‑product, L2)
  - Collection naming, typically `{tenant_id}_{agent_id}`

### Position in the Pipeline

1. Receives embeddings + metadata from `embedding/`.
2. Upserts vectors into the chosen vector DB collection.
3. Persists collection and vector DB configuration back to Tenant/Agent records.


