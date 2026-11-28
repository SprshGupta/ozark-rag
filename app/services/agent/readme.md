Agent Service
=============

The `agent` service manages **agent configuration and metadata** for IntelliRAG. It owns the Agent schema, validates configs, and exposes CRUD plus helper endpoints so search and ingestion pipelines can pull the right settings for a `(tenant_id, agent_id)` pair.

### What It Manages

- **Agent metadata** — `name`, `domain`, `category`, `document_types`, `document_count`.
- **Processing strategy** — `chunking_type`, `embedding_type`, `indexing_algo`, `vector_db`, `search_query`.
- **Model selection** — `llm_name` and any agent-level system prompts/templates.
- **Vector mapping** — `collection_id` tying the agent to a vector DB collection.
- **Tenant linkage** — every agent is scoped to a `tenant_id` with role-aware access.

### Core Responsibilities

1. **CRUD for Agents**  
   - Create/update/delete/read Agent records using the Agent schema.
2. **Config validation**  
   - Ensure chunking/embedding/vector DB options are consistent with Tenant settings and supported providers.
3. **Config serving**  
   - Provide a consolidated agent config object used by ingestion (`upload`, `data-extraction`, `chunking`, `embedding`, `vector-store`) and search (`query-normalizer`, `retriever`, `re-rank`, `response-generator`, `post-processer`).
4. **Prompt and query templates**  
   - Store/retrieve agent system prompts and optional `search_query` templates for domain-aware search.
5. **Metrics hooks**  
   - Expose identifiers (`agent_id`, `tenant_id`, `collection_id`) used by cost/latency services.

### High-Level Flows

- **Create/Update Agent**
  1. Validate tenant ownership and role (`admin`, `tenant_admin`, `agent_user`).
  2. Validate config fields: `chunking_type`, `embedding_type`, `indexing_algo`, `vector_db`, `llm_name`.
  3. Optionally request recommendations from the `recommendation-engine` to fill defaults.
  4. Persist Agent schema with `collection_id` mapping and any prompt/query templates.

- **Serve Config to Pipelines**
  1. Receive `(tenant_id, agent_id)` lookup.
  2. Return consolidated config (chunking, embedding, vector DB, LLM, prompts, `collection_id`).
  3. Downstream services use this to execute ingestion and search steps consistently.

### Related High-Level APIs

- `POST /agent/create`
- `PUT /agent/update`
- `DELETE /agent/delete`
- `GET /agent/list`

### Dependencies & Touchpoints

- **Schemas:** Agent schema (agent metadata and configs), Tenant schema (defaults and vector DB config).
- **Services:** `recommendation-engine` (suggest configs), `inegestion` pipeline (uses chunking/embedding/vector-store choices), `search` pipeline (uses search_query, prompts, and vector config), `cost-calculator` / `latency-calculator` (consumes agent/tenant IDs and collection IDs).


