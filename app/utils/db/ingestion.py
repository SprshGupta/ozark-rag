import uuid
from typing import List, Optional, Dict, Any
from fastapi import HTTPException
from datetime import datetime, timezone
from utils.db.db_connection import get_sqlite_connection
from utils.db.json_utils import serialize_to_json, deserialize_from_json
from schemas.ingest import StagesSchema, StageSchema, StatusEnum, VectorDBSchema
from schemas.user import UserResponse


async def create_ingestion(
    ingest_id: str,
    source_id: str,
    tenant_id: str,
    agent_id: str,
    stages: Dict[str, Dict[str, Any]],
    vector_db: Optional[VectorDBSchema] = None,
    created_by: Optional[UserResponse] = None
) -> Dict[str, Any]:
    """Create a new ingestion"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        # Serialize created_by if it's a UserResponse
        created_by_json = None
        if created_by:
            created_by_json = serialize_to_json(created_by)
        
        # Serialize stages
        stages_json = serialize_to_json(stages)
        
        # Serialize vector_db
        vector_db_json = None
        if vector_db:
            vector_db_json = serialize_to_json(vector_db)
        
        now = datetime.now(timezone.utc).isoformat()
        
        await cursor.execute("""
            INSERT INTO ingestions (
                ingest_id, source_id, tenant_id, agent_id,
                status, progress, stages, vector_db, created_at, updated_at, created_by
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            ingest_id,
            source_id,
            tenant_id,
            agent_id,
            StatusEnum.processing.value,
            0,  # Initial progress
            stages_json,
            vector_db_json,
            now,
            now,
            created_by_json,
        ))
        
        await conn.commit()
        
        # Return the created ingestion
        return await get_ingestion_by_id(ingest_id)
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error creating ingestion: {str(e)}")
    finally:
        await conn.close()


async def get_ingestion_by_id(ingest_id: str) -> Dict[str, Any]:
    """Get ingestion by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("SELECT * FROM ingestions WHERE ingest_id = ?", (ingest_id,))
        row = await cursor.fetchone()
        
        if not row:
            raise HTTPException(status_code=404, detail="Ingestion not found")
        
        return _row_to_ingestion_dict(row)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving ingestion: {str(e)}")
    finally:
        await conn.close()


async def update_ingestion_stage(
    ingest_id: str,
    stage_name: str,
    status: str,
    error: Optional[str] = None
) -> Dict[str, Any]:
    """Update a specific stage status in an ingestion"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        # Get current ingestion
        await cursor.execute("SELECT * FROM ingestions WHERE ingest_id = ?", (ingest_id,))
        row = await cursor.fetchone()
        
        if not row:
            raise HTTPException(status_code=404, detail="Ingestion not found")
        
        # Deserialize stages
        stages = deserialize_from_json(row["stages"])
        if not stages:
            stages = {}
        
        # Update the specific stage
        if stage_name not in stages:
            stages[stage_name] = {
                "status": "pending",
                "started_at": None,
                "completed_at": None,
                "error": None
            }
        
        stages[stage_name]["status"] = status
        now = datetime.now(timezone.utc).isoformat()
        
        if status == "processing":
            stages[stage_name]["started_at"] = now
        elif status in ["completed", "failed"]:
            stages[stage_name]["completed_at"] = now
            if error:
                stages[stage_name]["error"] = error
        
        # Calculate progress: each stage is 25%
        completed_stages = sum(1 for stage in stages.values() if stage.get("status") == "completed")
        progress = completed_stages * 25
        
        # Determine overall status
        overall_status = StatusEnum.processing.value
        if any(stage.get("status") == "failed" for stage in stages.values()):
            overall_status = StatusEnum.failed.value
        elif all(stage.get("status") == "completed" for stage in stages.values()):
            overall_status = StatusEnum.completed.value
            progress = 100
        
        # Serialize stages back
        stages_json = serialize_to_json(stages)
        
        # Update the ingestion
        await cursor.execute("""
            UPDATE ingestions
            SET stages = ?, status = ?, progress = ?, updated_at = ?
            WHERE ingest_id = ?
        """, (
            stages_json,
            overall_status,
            progress,
            now,
            ingest_id
        ))
        
        await conn.commit()
        
        # Return updated ingestion
        return await get_ingestion_by_id(ingest_id)
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error updating ingestion stage: {str(e)}")
    finally:
        await conn.close()


async def update_ingestion_status(
    ingest_id: str,
    status: Optional[str] = None,
    error: Optional[str] = None
) -> Dict[str, Any]:
    """Update ingestion status and error"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        update_fields = []
        values = []
        
        if status:
            update_fields.append("status = ?")
            values.append(status)
        
        if error is not None:
            update_fields.append("error = ?")
            values.append(error)
        
        if not update_fields:
            return await get_ingestion_by_id(ingest_id)
        
        update_fields.append("updated_at = ?")
        values.append(datetime.now(timezone.utc).isoformat())
        values.append(ingest_id)
        
        query = f"UPDATE ingestions SET {', '.join(update_fields)} WHERE ingest_id = ?"
        await cursor.execute(query, values)
        
        await conn.commit()
        
        return await get_ingestion_by_id(ingest_id)
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error updating ingestion status: {str(e)}")
    finally:
        await conn.close()


async def get_all_ingestions(
    tenant_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    status: Optional[str] = None,
    page: Optional[int] = None,
    size: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Get all ingestions, optionally filtered by tenant_id, agent_id, and status. Paginates if page and size are provided."""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        query = "SELECT * FROM ingestions WHERE 1=1"
        params = []

        if tenant_id:
            query += " AND tenant_id = ?"
            params.append(tenant_id)
        if agent_id:
            query += " AND agent_id = ?"
            params.append(agent_id)
        if status:
            query += " AND status = ?"
            params.append(status)

        query += " ORDER BY created_at DESC"

        if page is not None and size is not None:
            offset = (page - 1) * size
            query += " LIMIT ? OFFSET ?"
            params.extend([size, offset])

        await cursor.execute(query, params)
        rows = await cursor.fetchall()

        return [_row_to_ingestion_dict(row) for row in rows]

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving ingestions: {str(e)}")
    finally:
        await conn.close()


async def delete_ingestion(ingest_id: str) -> None:
    """Delete ingestion by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("SELECT ingest_id FROM ingestions WHERE ingest_id = ?", (ingest_id,))
        if not await cursor.fetchone():
            raise HTTPException(status_code=404, detail="Ingestion not found")
        
        await cursor.execute("DELETE FROM ingestions WHERE ingest_id = ?", (ingest_id,))
        await conn.commit()
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error deleting ingestion: {str(e)}")
    finally:
        await conn.close()


async def check_ingestion_exists_for_source(source_id: str) -> bool:
    """Check if any ingestion exists for a source_id"""
    try:
        ingestions = await get_all_ingestions()
        for ingestion in ingestions:
            if ingestion.get("source_id") == source_id:
                return True
        return False
    except Exception:
        return False


def _row_to_ingestion_dict(row) -> Dict[str, Any]:
    """Convert database row to ingestion dictionary"""
    stages = deserialize_from_json(row["stages"])
    created_by = None
    if "created_by" in row and row["created_by"]:
        created_by = deserialize_from_json(row["created_by"], model_class=UserResponse)
    
    vector_db = None
    if "vector_db" in row and row["vector_db"]:
        vector_db = deserialize_from_json(row["vector_db"], model_class=VectorDBSchema)
    
    error = None
    if "error" in row:
        error = row["error"]
    
    return {
        "ingest_id": row["ingest_id"],
        "source_id": row["source_id"],
        "tenant_id": row["tenant_id"],
        "agent_id": row["agent_id"],
        "status": row["status"],
        "progress": row["progress"],
        "stages": stages,
        "vector_db": vector_db,
        "error": error,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "created_by": created_by
    }

