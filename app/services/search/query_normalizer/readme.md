Query Normalizer Service (`query-normalizer/`)
=============================================

This module handles **query understanding and rewriting** before retrieval.

### Responsibilities

- Reframe and enrich user queries:
  - LLM‑based query rewriting
  - Domain‑aware normalization using Tenant/Agent metadata
- Apply optional transformations:
  - Expand acronyms or domain‑specific terms
  - Normalize language/phrasing
  - Add filters or constraints derived from Agent configuration

### Position in the Pipeline

1. Receives raw `query`, `tenant_id`, and `agent_id` from the HL `/search` API.
2. Produces a normalized query object consumed by the `retriever/` and `re-rank/` modules.


