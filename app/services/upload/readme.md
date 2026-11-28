Upload Service (`upload/`)
==========================

This module handles **document and source upload** for the ingestion pipeline.

### Responsibilities

- Accept incoming sources for ingestion:
  - Uploaded files (e.g. PDF, DOCX, TXT, CSV)
  - URLs (web pages, S3/object‑store URLs, etc.)
- Validate and normalize upload metadata:
  - `tenant_id`, `agent_id`
  - `data_type` / source type
  - Storage configuration (e.g. storage_type, bucket_name)
- Store raw content or references in the configured storage backend.
- Trigger the next step in the ingestion flow (`data-extraction`).

### Related High‑Level API

- `POST /data/upload`
  - Params: `document/file`, `source_url`, `data_type`


