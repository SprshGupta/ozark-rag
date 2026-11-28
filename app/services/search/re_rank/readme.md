Re-rank Service (`re-rank/`)
============================

This module implements **reranking of retrieved chunks** before they are passed to the LLM.

### Responsibilities

- Reorder candidate chunks to prioritize the most relevant context:
  - LLM‑based reranking models
  - Embedding‑based or heuristic scoring
- Respect per‑tenant/agent search configuration:
  - Max context size / number of chunks
  - Domain‑specific scoring rules
- Produce a final ordered list of chunks for answer generation.

### Position in the Pipeline

1. Receives candidate chunks from `retriever/`.
2. Outputs a ranked subset of chunks to `response-generator/`.


