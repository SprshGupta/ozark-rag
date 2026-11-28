Retriever Service (`retriever/`)
================================

This module wraps **vector DB retrieval** for the search pipeline.

### Responsibilities

- Query the vector store (via ingestion `vector-store/` or direct client) using:
  - Normalized user query embeddings
  - Tenant/Agent vector DB configuration (collection, index parameters)
- Retrieve top‑k candidate chunks and their metadata.
- Respect per‑agent search configuration:
  - Custom `agent.search_query` templates if defined
  - Default dynamic query generation otherwise

### Position in the Pipeline

1. Receives normalized query and vector DB config from `query-normalizer/` and Tenant/Agent metadata.
2. Returns candidate chunks for ranking by the `re-rank/` module.


