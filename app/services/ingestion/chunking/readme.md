Chunking Service (`chunking/`)
==============================

This module implements **text chunking strategies** used in the ingestion pipeline.

### Responsibilities

- Support multiple chunking modes:
  - `POST /chunk/fixed` — fixed‑size token/character chunks
  - `POST /chunk/semantic` — semantic/sentence/paragraph‑aware chunks
  - `POST /chunk/recursive` — hierarchical/recursive splitting
- Configure chunking based on:
  - Tenant and Agent configuration (`chunking_type`)
  - Domain, document type, and target LLM context window
- Enrich chunks with metadata:
  - `document_id`, page number, section, filename, tags, etc.

### Position in the Pipeline

1. Receives cleaned text + metadata from `data-extraction/`.
2. Produces final process‑ready chunks for the `embedding/` module.


