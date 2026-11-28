Cost Calculator Service
=======================

This service is responsible for **cost accounting** across IntelliRAG’s ingestion and search pipelines.

### Responsibilities

- **Track per‑stage cost**:
  - Data extraction, preprocessing, and chunking
  - Embedding generation (LLM/token cost)
  - Vector indexing and storage
  - LLM generation cost in the search pipeline
- **Aggregate cost metrics**:
  - Per query cost
  - Per ingestion job cost
  - Overall tenant/agent cost summaries
- **Expose cost views** used by the high‑level APIs:
  - `GET /cost/overall`
  - `GET /cost/search`
  - `GET /cost/ingestion`

### Typical Data Flow

1. Low‑level services (ingestion, search, vector store, LLM) log their cost events.
2. Cost calculator aggregates these events per `tenant_id`, `agent_id`, and pipeline run.
3. High‑level cost APIs read from the aggregated cost store to return structured metrics.

### Related Schemas

- **Cost & Latency Schema** includes:
  - `data_extraction_config`
  - `chunking_config`
  - `embedding_config`
  - `indexing_config`
  - `llm_config`
  - `vector_db_config`


