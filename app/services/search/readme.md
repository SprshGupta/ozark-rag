Search Services
===============

The `search` package implements the **search and answer‑generation pipeline** for IntelliRAG. It covers query normalization, retrieval, reranking, LLM answer generation, and post‑processing.

### High‑Level Flow

1. Load vector DB configuration from the Tenant/Agent schemas.
2. Normalize or rewrite the incoming user query.
3. Build a search query using agent‑specific templates if configured.
4. Retrieve top‑k candidate chunks from the vector DB.
5. Rerank candidates using LLM‑based or embedding‑based reranking.
6. Generate the final answer via LLM using an Agent system prompt.
7. Post‑process and validate the answer before returning it.

Submodules:

- `query-normalizer/` — query understanding and rewriting
- `retriever/` — vector DB retrieval
- `re-rank/` — reranking of retrieved chunks
- `response-generator/` — LLM answer generation
- `post-processer/` — validation and formatting of the final response

### Related High‑Level API

- `POST /search`
  - Params: `query`, `agent_id`, `tenant_id`


