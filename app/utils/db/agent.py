import uuid
from typing import List, Optional
from fastapi import HTTPException
from utils.db.db_connection import get_sqlite_connection
from utils.db.json_utils import serialize_to_json, deserialize_from_json
from schemas.agent import (
    AgentCreate,
    AgentUpdate,
    AgentResponse,
    Prompts,
    Deployment,
    LLMProvider,
    LLMRoutingFlag,
    EmbeddingProvider,
)
from schemas.ingest import VectorDBSchema
from app.utils.logger_utils import logger


async def create_agent(agent: AgentCreate) -> AgentResponse:
    """Create a new agent"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        agent_id = str(uuid.uuid4())

        # Serialize JSON-like fields
        tags_json = serialize_to_json(agent.tags)
        metadata_json = serialize_to_json(agent.metadata)
        deployment_json = serialize_to_json(agent.deployment)
        document_ids_json = serialize_to_json(agent.document_ids)
        starter_questions_json = serialize_to_json(agent.starter_questions)
        vector_db_json = serialize_to_json(agent.vector_db)
        prompts_json = serialize_to_json(agent.prompts)
        llm_provider_json = serialize_to_json(agent.llm_provider)
        embedding_provider_json = serialize_to_json(agent.embedding_provider)

        await cursor.execute(
            """
            INSERT INTO agents (
                id, tenant_id, name, domain, category, document_ingestions_count,
                description, type, status, owner_user_id, owner,
                created_at, updated_at, last_run, success_rate, latency,
                total_requests, average_cost_per_request,
                average_time_to_first_token_per_request, average_latency,
                tags, metadata, logo_url, deployment, document_ids, starter_questions, vector_db, prompts, llm_provider, embedding_provider, llm_routing
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                agent_id,
                agent.tenant_id,
                agent.name,
                agent.domain or "",  # Provide empty string default if None
                agent.category,
                agent.document_ingestions_count or 0,
                agent.description,
                agent.type,
                agent.status,
                agent.owner_user_id,
                agent.owner,
                agent.created_at,
                agent.updated_at,
                agent.last_run,
                agent.success_rate or 0,
                agent.latency or 0,
                agent.total_requests or 0,
                agent.average_cost_per_request or 0.0,
                agent.average_time_to_first_token_per_request or 0.0,
                agent.average_latency or 0.0,
                tags_json,
                metadata_json,
                agent.logo_url,
                deployment_json,
                document_ids_json,
                starter_questions_json,
                vector_db_json,
                prompts_json,
                llm_provider_json,
                embedding_provider_json,
                agent.llm_routing.value if agent.llm_routing else None,
            ),
        )

        await conn.commit()

        return await get_agent_by_id(agent_id)

    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error creating agent: {str(e)}")
    finally:
        await conn.close()


async def get_agent_by_id(agent_id: str) -> AgentResponse:
    """Get agent by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute("SELECT * FROM agents WHERE id = ?", (agent_id,))
        row = await cursor.fetchone()

        if not row:
            raise HTTPException(status_code=404, detail="Agent not found")

        return _row_to_agent_response(row)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving agent: {str(e)}")
    finally:
        await conn.close()


async def get_all_agents(tenant_id: Optional[str] = None, page: Optional[int] = None, size: Optional[int] = None):
    """Get all agents, optionally filtered by tenant_id. If page and size are provided, returns paginated results."""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        use_pagination = page is not None and size is not None

        if use_pagination:
            offset = (page - 1) * size
            if tenant_id:
                await cursor.execute(
                    "SELECT * FROM agents WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant_id, size, offset),
                )
            else:
                await cursor.execute(
                    "SELECT * FROM agents ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (size, offset),
                )
        else:
            if tenant_id:
                await cursor.execute(
                    "SELECT * FROM agents WHERE tenant_id = ? ORDER BY created_at DESC",
                    (tenant_id,),
                )
            else:
                await cursor.execute("SELECT * FROM agents ORDER BY created_at DESC")

        rows = await cursor.fetchall()
        return [_row_to_agent_response(row) for row in rows]

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving agents: {str(e)}")
    finally:
        await conn.close()


async def update_agent(agent_id: str, agent_update: AgentUpdate) -> AgentResponse:
    """Update agent by ID - supports partial updates"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        # Ensure agent exists
        await cursor.execute("SELECT * FROM agents WHERE id = ?", (agent_id,))
        existing = await cursor.fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Agent not found")

        # Get only fields that were explicitly set in the request
        # This allows partial updates - only update fields that were provided
        explicitly_set_fields = agent_update.model_dump(exclude_unset=True)

        update_fields = []
        values = []

        def add_field(field_name: str, value):
            """Add field to update if it was explicitly set"""
            if field_name in explicitly_set_fields:
                update_fields.append(f"{field_name} = ?")
                values.append(value)

        # Handle simple fields
        add_field("name", agent_update.name)
        add_field("domain", agent_update.domain)
        add_field("category", agent_update.category)
        add_field("document_ingestions_count", agent_update.document_ingestions_count)
        add_field("description", agent_update.description)
        add_field("type", agent_update.type)
        add_field("status", agent_update.status)
        add_field("owner_user_id", agent_update.owner_user_id)
        add_field("owner", agent_update.owner)
        add_field("created_at", agent_update.created_at)
        add_field("updated_at", agent_update.updated_at)
        add_field("last_run", agent_update.last_run)
        add_field("success_rate", agent_update.success_rate)
        add_field("latency", agent_update.latency)
        add_field("total_requests", agent_update.total_requests)
        add_field("average_cost_per_request", agent_update.average_cost_per_request)
        add_field(
            "average_time_to_first_token_per_request",
            agent_update.average_time_to_first_token_per_request,
        )
        add_field("average_latency", agent_update.average_latency)
        add_field("logo_url", agent_update.logo_url)
        
        # Handle JSON-serialized fields (only if explicitly set)
        if "tags" in explicitly_set_fields:
            add_field("tags", serialize_to_json(agent_update.tags))
        if "metadata" in explicitly_set_fields:
            add_field("metadata", serialize_to_json(agent_update.metadata))
        if "deployment" in explicitly_set_fields:
            add_field("deployment", serialize_to_json(agent_update.deployment))
        if "document_ids" in explicitly_set_fields:
            add_field("document_ids", serialize_to_json(agent_update.document_ids))
        if "starter_questions" in explicitly_set_fields:
            add_field("starter_questions", serialize_to_json(agent_update.starter_questions))
        if "vector_db" in explicitly_set_fields:
            add_field("vector_db", serialize_to_json(agent_update.vector_db))
        if "prompts" in explicitly_set_fields:
            # Allow setting prompts to None to clear it, or to a Prompts object
            prompts_value = serialize_to_json(agent_update.prompts)
            update_fields.append("prompts = ?")
            values.append(prompts_value)
        if "llm_provider" in explicitly_set_fields:
            update_fields.append("llm_provider = ?")
            values.append(serialize_to_json(agent_update.llm_provider))
        if "embedding_provider" in explicitly_set_fields:
            update_fields.append("embedding_provider = ?")
            values.append(serialize_to_json(agent_update.embedding_provider))
        if "llm_routing" in explicitly_set_fields:
            update_fields.append("llm_routing = ?")
            values.append(agent_update.llm_routing.value if agent_update.llm_routing else None)

        if not update_fields:
            return _row_to_agent_response(existing)

        update_fields.append("updated_at = CURRENT_TIMESTAMP")
        values.append(agent_id)

        query = f"UPDATE agents SET {', '.join(update_fields)} WHERE id = ?"
        await cursor.execute(query, values)

        await conn.commit()

        return await get_agent_by_id(agent_id)

    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error updating agent: {str(e)}")
    finally:
        await conn.close()


async def delete_agent(agent_id: str) -> None:
    """Delete agent by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute("SELECT id FROM agents WHERE id = ?", (agent_id,))
        if not await cursor.fetchone():
            raise HTTPException(status_code=404, detail="Agent not found")

        await cursor.execute("DELETE FROM agents WHERE id = ?", (agent_id,))
        await conn.commit()

    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error deleting agent: {str(e)}")
    finally:
        await conn.close()


async def check_agent_exists(agent_id: str) -> bool:
    """Check if agent exists in database"""
    try:
        await get_agent_by_id(agent_id)
        return True
    except HTTPException:
        return False
    except Exception:
        return False


async def sync_all_agents_ingestions_count() -> List[dict]:
    """
    Recalculate and set document_ingestions_count for every agent by counting
    their actual ingestion records. Returns a list of updated agent summaries.
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    try:
        # Fetch actual ingestion counts per agent in one query
        await cursor.execute(
            "SELECT agent_id, COUNT(*) AS cnt FROM ingestions GROUP BY agent_id"
        )
        rows = await cursor.fetchall()
        counts_by_agent: dict = {row["agent_id"]: row["cnt"] for row in rows}

        # Fetch all agent ids
        await cursor.execute("SELECT id FROM agents")
        agent_rows = await cursor.fetchall()
        agent_ids = [r["id"] for r in agent_rows]

        # Bulk update in a single transaction
        updated = []
        for agent_id in agent_ids:
            count = counts_by_agent.get(agent_id, 0)
            await cursor.execute(
                "UPDATE agents SET document_ingestions_count = ? WHERE id = ?",
                (count, agent_id),
            )
            updated.append({"agent_id": agent_id, "document_ingestions_count": count})

        await conn.commit()
        return updated

    except Exception as e:
        await conn.rollback()
        logger.error(f"Failed to sync document_ingestions_count: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to sync ingestions count: {str(e)}")
    finally:
        await conn.close()


async def increment_document_ingestions_count(agent_id: str) -> None:
    """Atomically increment (or decrement with negative delta) document_ingestions_count for an agent"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    try:
        await cursor.execute(
            "UPDATE agents SET document_ingestions_count = MAX(0, COALESCE(document_ingestions_count, 0) + 1) WHERE id = ?",
            (agent_id,),
        )
        await conn.commit()
    except Exception as e:
        await conn.rollback()
        logger.error(f"Failed to update document_ingestions_count for agent {agent_id}: {e}")
    finally:
        await conn.close()

async def decrement_document_ingestions_count(agent_id: str) -> None:
    """Atomically decrement document_ingestions_count for an agent, ensuring it doesn't go below zero"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    try:
        await cursor.execute(
            "UPDATE agents SET document_ingestions_count = MAX(0, COALESCE(document_ingestions_count, 0) - 1) WHERE id = ?",
            (agent_id,),
        )
        await conn.commit()
    except Exception as e:
        await conn.rollback()
        logger.error(f"Failed to decrement document_ingestions_count for agent {agent_id}: {e}")
    finally:
        await conn.close()

def _row_to_agent_response(row) -> AgentResponse:
    """Convert database row to AgentResponse"""
    tags = deserialize_from_json(row["tags"])
    metadata = deserialize_from_json(row["metadata"])
    deployment_data = None
    try:
        row_keys = list(row.keys()) if hasattr(row, 'keys') else []
        if "deployment" in row_keys:
            deployment_value = row["deployment"]
            if deployment_value is not None and deployment_value != "":
                # First deserialize the JSON string
                raw_data = deserialize_from_json(deployment_value, model_class=None, is_list=False)
                
                # Convert to Deployment object if it's a dict
                if isinstance(raw_data, dict):
                    deployment_data = Deployment(**raw_data)
                elif raw_data is None:
                    deployment_data = None
    except (KeyError, AttributeError, TypeError, ValueError) as e:
        # Column doesn't exist or can't be accessed - this is OK for optional fields
        logger.error(f"Error accessing deployment column: {e}")
        deployment_data = None
    document_ids = deserialize_from_json(row["document_ids"])
    starter_questions = deserialize_from_json(row["starter_questions"])
    vector_db = None
    if "vector_db" in row and row["vector_db"]:
        vector_db = deserialize_from_json(row["vector_db"], model_class=VectorDBSchema)
    prompts = None
    # First verify from DB fetch that it has value, then deserialize
    try:
        # Check if prompts column exists in the row
        row_keys = list(row.keys()) if hasattr(row, 'keys') else []
        if "prompts" not in row_keys:
            logger.warning(f"Prompts column not found in row. Available columns: {row_keys}")
            prompts = None
        else:
            # Get the raw value from database
            prompts_value = row["prompts"]
            
            # Check if value exists and is not empty
            if prompts_value is not None and prompts_value != "":
                try:
                    # Deserialize the JSON string to Prompts object
                    prompts = deserialize_from_json(prompts_value, model_class=Prompts)
                except Exception as e:
                    logger.error(f"Error deserializing prompts: {e}, raw value: {repr(prompts_value)}", exc_info=True)
                    prompts = None
            else:
                prompts = None
    except (KeyError, AttributeError, TypeError) as e:
        # Column doesn't exist or can't be accessed - this is OK for optional fields
        logger.error(f"Error accessing prompts column: {e}")
        prompts = None

    llm_provider = None
    try:
        row_keys = list(row.keys()) if hasattr(row, 'keys') else []
        if "llm_provider" in row_keys:
            llm_provider_value = row["llm_provider"]
            if llm_provider_value is not None and llm_provider_value != "":
                llm_provider = deserialize_from_json(llm_provider_value, model_class=LLMProvider)
    except (KeyError, AttributeError, TypeError, ValueError) as e:
        logger.error(f"Error accessing llm_provider column: {e}")
        llm_provider = None

    embedding_provider = None
    try:
        row_keys = list(row.keys()) if hasattr(row, 'keys') else []
        if "embedding_provider" in row_keys:
            embedding_provider_value = row["embedding_provider"]
            if embedding_provider_value is not None and embedding_provider_value != "":
                embedding_provider = deserialize_from_json(
                    embedding_provider_value, model_class=EmbeddingProvider
                )
    except (KeyError, AttributeError, TypeError, ValueError) as e:
        logger.error(f"Error accessing embedding_provider column: {e}")
        embedding_provider = None

    llm_routing = None
    try:
        row_keys = list(row.keys()) if hasattr(row, 'keys') else []
        if "llm_routing" in row_keys:
            llm_routing_value = row["llm_routing"]
            if llm_routing_value is not None and llm_routing_value != "":
                llm_routing = LLMRoutingFlag(str(llm_routing_value).lower())
    except (KeyError, AttributeError, TypeError, ValueError) as e:
        logger.error(f"Error accessing llm_routing column: {e}")
        llm_routing = None

    document_ingestions_count = 0
    try:
        row_keys = list(row.keys()) if hasattr(row, 'keys') else []
        if "document_ingestions_count" in row_keys and row["document_ingestions_count"] is not None:
            document_ingestions_count = int(row["document_ingestions_count"])
    except (KeyError, AttributeError, TypeError, ValueError):
        document_ingestions_count = 0

    return AgentResponse(
        id=row["id"],
        tenant_id=row["tenant_id"],
        name=row["name"],
        domain=row["domain"],
        category=row["category"],
        document_ingestions_count=document_ingestions_count,
        description=row["description"],
        type=row["type"],
        status=row["status"],
        owner_user_id=row["owner_user_id"],
        owner=row["owner"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        last_run=row["last_run"],
        success_rate=row["success_rate"],
        latency=row["latency"],
        total_requests=row["total_requests"],
        average_cost_per_request=row["average_cost_per_request"],
        average_time_to_first_token_per_request=row[
            "average_time_to_first_token_per_request"
        ],
        average_latency=row["average_latency"],
        tags=tags,
        metadata=metadata,
        logo_url=row["logo_url"],
        deployment=deployment_data,
        document_ids=document_ids,
        starter_questions=starter_questions,
        vector_db=vector_db,
        prompts=prompts,
        llm_provider=llm_provider,
        embedding_provider=embedding_provider,
        llm_routing=llm_routing,
    )


async def get_tenant_id_by_agent_id(agent_id: str) -> Optional[str]:
    """Helper function to get tenant_id for a given agent_id"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    try:
        await cursor.execute("SELECT tenant_id FROM agents WHERE id = ?", (agent_id,))
        row = await cursor.fetchone()
        if row:
            return row["tenant_id"]
        return None
    except Exception as e:
        logger.error(f"Error fetching tenant_id for agent_id {agent_id}: {e}")
        return None
    finally:
        await conn.close()