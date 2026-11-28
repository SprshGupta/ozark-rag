Post-processor Service (`post-processer/`)
=========================================

This module handles **validation and formatting** of LLM answers before they are returned to the client.

### Responsibilities

- Validate and refine LLM outputs:
  - `POST /postprocess/validate`
  - `POST /postprocess/structure`
- Apply domain‑specific rules:
  - Fact‑checking against retrieved context (where applicable)
  - Enforcing formatting standards (lists, sections, field mappings)
  - Redacting or masking sensitive information if required
- Produce the final response object returned by the HL `/search` API.

### Position in the Pipeline

1. Receives raw LLM answer and context from `response-generator/`.
2. Outputs the final, client‑ready response.


