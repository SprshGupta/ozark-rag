import uuid
from typing import Optional, List
from fastapi import HTTPException
from datetime import datetime, timezone
from utils.db.db_connection import get_sqlite_connection
from utils.db.json_utils import serialize_to_json, deserialize_from_json
from schemas.ingest import DataSource, SourceType, DocumentType, DataSourceStatus
from schemas.user import UserResponse
from app.utils.logger_utils import logger


async def create_data_source(data_source: DataSource) -> DataSource:
    """Create a new data source"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        # Serialize created_by if it's a UserResponse
        created_by_json = None
        if data_source.created_by:
            created_by_json = serialize_to_json(data_source.created_by)
        
        await cursor.execute("""
            INSERT INTO data_sources (
                source_id, source_url, source_type, document_type,
                tenant_id, agent_id, status, created_at, created_by, media_urls
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data_source.source_id,
            data_source.source_url,
            data_source.source_type.value if data_source.source_type and isinstance(data_source.source_type, SourceType) else (data_source.source_type or None),
            data_source.document_type.value if data_source.document_type and isinstance(data_source.document_type, DocumentType) else data_source.document_type,
            data_source.tenant_id,
            data_source.agent_id,
            data_source.status.value if data_source.status and isinstance(data_source.status, DataSourceStatus) else (data_source.status or "active"),  # Default to "active" if not provided
            data_source.created_at.isoformat() if data_source.created_at and isinstance(data_source.created_at, datetime) else (data_source.created_at or datetime.now(timezone.utc).isoformat()),
            created_by_json,
            serialize_to_json(data_source.media_urls),
        ))
        
        await conn.commit()
        
        # Return the created data source
        return await get_data_source_by_id(data_source.source_id)
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error creating data source: {str(e)}")
    finally:
        await conn.close()


async def get_data_source_by_id(source_id: str) -> DataSource:
    """Get data source by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("SELECT * FROM data_sources WHERE source_id = ?", (source_id,))
        row = await cursor.fetchone()
        
        if not row:
            raise HTTPException(status_code=404, detail="Data source not found")
        
        return _row_to_data_source(row)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving data source: {str(e)}")
    finally:
        await conn.close()


async def update_data_source(source_id: str, data_source_update: dict) -> DataSource:
    """Update data source by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        # Check if data source exists
        await cursor.execute("SELECT * FROM data_sources WHERE source_id = ?", (source_id,))
        existing = await cursor.fetchone()
        
        if not existing:
            raise HTTPException(status_code=404, detail="Data source not found")
        
        # Build update query dynamically
        update_fields = []
        values = []
        
        if "source_url" in data_source_update:
            update_fields.append("source_url = ?")
            values.append(data_source_update["source_url"])
        if "source_type" in data_source_update:
            source_type = data_source_update["source_type"]
            update_fields.append("source_type = ?")
            values.append(source_type.value if isinstance(source_type, SourceType) else source_type)
        if "document_type" in data_source_update:
            document_type = data_source_update["document_type"]
            update_fields.append("document_type = ?")
            values.append(document_type.value if document_type and isinstance(document_type, DocumentType) else document_type)
        if "status" in data_source_update:
            update_fields.append("status = ?")
            values.append(data_source_update["status"])
        if "media_urls" in data_source_update:
            update_fields.append("media_urls = ?")
            values.append(serialize_to_json(data_source_update["media_urls"]))
        
        if not update_fields:
            # No fields to update, return existing data source
            return _row_to_data_source(existing)
        
        values.append(source_id)
        
        query = f"UPDATE data_sources SET {', '.join(update_fields)} WHERE source_id = ?"
        await cursor.execute(query, values)
        
        await conn.commit()
        
        # Return updated data source
        return await get_data_source_by_id(source_id)
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error updating data source: {str(e)}")
    finally:
        await conn.close()


async def get_data_sources_by_agent_id(agent_id: str, status: Optional[str] = None) -> List[DataSource]:
    """
    Get all data sources for a specific agent.
    
    Args:
        agent_id: The agent's unique identifier
        status: Optional status filter (e.g., 'active', 'inactive')
        
    Returns:
        List of DataSource objects
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        if status:
            await cursor.execute(
                "SELECT * FROM data_sources WHERE agent_id = ? AND status = ? ORDER BY created_at DESC",
                (agent_id, status)
            )
        else:
            await cursor.execute(
                "SELECT * FROM data_sources WHERE agent_id = ? ORDER BY created_at DESC",
                (agent_id,)
            )
        
        rows = await cursor.fetchall()
        return [_row_to_data_source(row) for row in rows]
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving data sources: {str(e)}")
    finally:
        await conn.close()


async def get_all_data_sources() -> List[DataSource]:
    """Get all data sources from database"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("SELECT * FROM data_sources ORDER BY created_at DESC")
        rows = await cursor.fetchall()
        return [_row_to_data_source(row) for row in rows]
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving data sources: {str(e)}")
    finally:
        await conn.close()


async def get_data_sources_count_by_agent_id(agent_id: str, status: Optional[str] = None) -> int:
    """
    Get count of data sources for a specific agent.
    
    Args:
        agent_id: The agent's unique identifier
        status: Optional status filter (e.g., 'active', 'inactive')
        
    Returns:
        Count of data sources
    """
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        if status:
            await cursor.execute(
                "SELECT COUNT(*) as count FROM data_sources WHERE agent_id = ? AND status = ?",
                (agent_id, status)
            )
        else:
            await cursor.execute(
                "SELECT COUNT(*) as count FROM data_sources WHERE agent_id = ?",
                (agent_id,)
            )
        
        result = await cursor.fetchone()
        return result["count"] if result else 0
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error counting data sources: {str(e)}")
    finally:
        await conn.close()


async def delete_data_source(source_id: str) -> None:
    """Delete data source by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        # Get the data source information before deletion for logging
        await cursor.execute("SELECT source_id, tenant_id, agent_id FROM data_sources WHERE source_id = ?", (source_id,))
        row = await cursor.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Data source not found")
        
        # Delete the data source
        await cursor.execute("DELETE FROM data_sources WHERE source_id = ?", (source_id,))
        await conn.commit()
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        logger.error(f"Error deleting data source {source_id}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error deleting data source: {str(e)}")
    finally:
        await conn.close()


async def check_source_exists(source_id: str) -> bool:
    """Check if data source exists in database"""
    try:
        await get_data_source_by_id(source_id)
        return True
    except HTTPException:
        return False
    except Exception:
        return False


def _row_to_data_source(row) -> DataSource:
    """Convert database row to DataSource"""
    created_by = None
    if row["created_by"]:
        created_by = deserialize_from_json(row["created_by"], model_class=UserResponse)
    
    return DataSource(
        source_id=row["source_id"],
        source_url=row["source_url"],
        source_type=SourceType(row["source_type"]) if row["source_type"] else None,
        document_type=DocumentType(row["document_type"]) if row["document_type"] else None,
        tenant_id=row["tenant_id"],
        agent_id=row["agent_id"],
        status=DataSourceStatus(row["status"]) if row["status"] else DataSourceStatus.active,
        created_at=datetime.fromisoformat(row["created_at"].replace('Z', '+00:00')) if isinstance(row["created_at"], str) else row["created_at"],
        created_by=created_by,
        media_urls=deserialize_from_json(row["media_urls"], is_list=True)
    )

