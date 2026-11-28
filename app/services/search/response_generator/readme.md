Response Generator Service (`response-generator/`)
==================================================

This module drives **LLM answer generation** using retrieved and reranked context.

### Responsibilities

- Build the final LLM prompt:
  - Agent system prompt (domain‑specific instructions)
  - User query
  - Reranked context chunks
- Call the configured LLM (`llm_name` from Agent or Tenant config).
- Produce a structured answer:
  - Plain text or structured formats (e.g. JSON) as required by the client.

### Position in the Pipeline

1. Receives user query and ranked chunks from `re-rank/`.
2. Produces the raw LLM answer for `post-processer/` to validate and format.


