Embedding Service (`embedding/`)
================================

This module integrates **embedding models** used to convert text chunks into dense vectors for semantic search.

### Responsibilities

- Provide a unified interface for embedding generation:
  - `POST /embedding/generate`
- Support configurable models:
  - Example: `"model": "text-embedding-3-large"`
  - Allow per‑tenant or per‑agent model selection (`embedding_type`)
- Handle batch embedding of many chunks efficiently.
- Return vectors and attach them to chunk metadata for indexing.

### Position in the Pipeline

1. Receives chunks and metadata from `chunking/`.
2. Calls the configured embedding backend (local/remote).
3. Forwards embeddings + metadata to `vector-store/` for indexing.


