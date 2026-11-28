Latency Calculator Service
==========================

This service is responsible for **latency measurement** across IntelliRAG’s ingestion and search pipelines.

### Responsibilities

- **Capture timing for each pipeline stage**:
  - Data extraction
  - Preprocessing and chunking
  - Embedding generation
  - Vector DB indexing and lookup
  - LLM generation and post‑processing
- **Compute aggregate metrics**:
  - Total ingestion latency
  - Total search latency
  - Per‑stage latency breakdowns
- **Support high‑level latency views** via:
  - `GET /cost/overall`
  - `GET /cost/search`
  - `GET /cost/ingestion`
    - (Using shared Cost & Latency Schema with the cost‑calculator service.)

### Metrics

Captured metrics typically include:

- Data extraction time
- Chunking time & memory use
- Embedding time / cost
- Indexing latency
- Vector DB lookup latency
- LLM generation latency
- Total search & ingestion latency


