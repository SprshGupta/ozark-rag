Recommendation Engine Service
=============================

This service acts as the **orchestration and policy brain** for IntelliRAG. It is responsible for **choosing and recommending the right configuration** for the ingestion and search pipelines for a given tenant/agent.

### Core Responsibilities

For a `(tenant_id, agent_id)` pair, this service decides:

- **Data extraction strategy**
  - Choose the correct extractor set (PDF, DOCX, HTML, CSV, web, etc.)
  - Configure extraction options (e.g., text only vs. structured tables)
- **Chunking strategy**
  - Select `chunking_type` (semantic / fixed‑token / recursive)
  - Optionally tune chunk size, overlap, and sectioning based on domain
- **Embedding configuration**
  - Select `embedding_type` and **embedding model** (e.g. `text-embedding-3-large`)
  - Set **embedding dimension** and related parameters
- **Vector DB configuration**
  - Choose the target vector DB (Chroma, Qdrant, Pinecone, etc.)
  - Recommend indexing algorithm (HNSW, IVF, FLAT) and distance metric (cosine, dot‑product, L2)
  - Recommend collection naming (e.g. `{tenant_id}_{agent_id}`)
- **LLM configuration**
  - Select `llm_name` for generation
  - Optionally choose system prompts/templates per agent/domain

### How It Fits Into IntelliRAG

- Reads from and writes to:
  - **Tenant Schema** — global tenant‑level defaults.
  - **Agent Schema** — agent/domain‑specific overrides (chunking_type, embedding_type, llm_name, collection_id, etc.).
- Produces a **consolidated config** object that is used by:
  - Ingestion services (`upload`, `data-extraction`, `chunking`, `embedding`, `vector-store`)
  - Search services (`query-normalizer`, `retriever`, `re-rank`, `response-generator`, `post-processer`)

This allows IntelliRAG to have a single place that determines *how* data should be processed and searched for each tenant and agent, while the other services focus on *executing* those decisions.
