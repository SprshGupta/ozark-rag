Ingestion Services
==================

The `inegestion` package implements the **data ingestion pipeline** for IntelliRAG. It orchestrates document upload, extraction, preprocessing, chunking, embedding, and vector store operations that ultimately populate collections for search.

### High‑Level Flow

1. Choose data extraction strategy based on source type.
2. Extract data via dedicated extractors (PDF, DOCX, HTML, CSV, web pages, etc.).
3. Preprocess and normalize text (cleaning, deduplication, etc.).
4. Chunk text using a configured chunking strategy.
5. Generate embeddings using the configured embedding model.
6. Index chunks and metadata into the configured vector DB collection.
7. Update Tenant/Agent metadata with collection and vector DB configuration.

Submodules:

- `upload/` — document/source upload and storage
- `data-extraction/` — source‑specific extractors
- `chunking/` — text chunking strategies
- `embedding/` — embedding model integration
- `vector-store/` — vector DB integration


