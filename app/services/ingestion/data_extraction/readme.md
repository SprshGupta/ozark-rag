Data Extraction Service (`data-extraction/`)
===========================================

This module provides **source‑specific extractors** for turning raw documents and URLs into clean, structured text ready for chunking and embedding.

### Responsibilities

- Implement low‑level extractors for multiple formats:
  - `POST /extract/pdf`
  - `POST /extract/docx`
  - `POST /extract/html`
  - `POST /extract/csv`
  - `POST /extract/webpage`
- Perform basic preprocessing and normalization:
  - Remove headers/footers, boilerplate, HTML tags
  - Normalize whitespace and encoding
  - Optionally de‑duplicate repeated lines
- Produce structured output:
  - Extracted text
  - Page/section metadata (for later chunk metadata)

### Position in the Pipeline

1. Called after `upload/` has stored or resolved the source.
2. Produces cleaned text plus metadata for use by `chunking/`.


