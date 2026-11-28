import uuid
from typing import List, Optional

from fastapi import HTTPException
from utils.db.db_connection import get_sqlite_connection
from schemas.credentials import ApiKeyCreate, ApiKeyUpdate, ApiKeyResponse


async def create_api_key(api_key: ApiKeyCreate) -> ApiKeyResponse:
    """Create a new API key record"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        key_id = str(uuid.uuid4())

        await cursor.execute(
            """
            INSERT INTO credentials (id, api_key, provider, connection_url, tenant_id)
            VALUES (?, ?, ?, ?, ?)
            """,
            (key_id, api_key.api_key, api_key.provider, api_key.connection_url, api_key.tenant_id),
        )

        await conn.commit()
        return await get_api_key_by_id(key_id)

    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error creating API key: {str(e)}")
    finally:
        await conn.close()


async def get_api_key_by_id(key_id: str) -> ApiKeyResponse:
    """Get API key by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute("SELECT * FROM credentials WHERE id = ?", (key_id,))
        row = await cursor.fetchone()

        if not row:
            raise HTTPException(status_code=404, detail="API key not found")

        return _row_to_response(row)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving API key: {str(e)}")
    finally:
        await conn.close()


async def get_api_key_by_tenant_and_provider(tenant_id: str, provider: str) -> Optional[ApiKeyResponse]:
    """Return the existing API key for a (tenant_id, provider) pair, or None if not found."""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute(
            "SELECT * FROM credentials WHERE tenant_id = ? AND provider = ?",
            (tenant_id, provider),
        )
        row = await cursor.fetchone()
        return _row_to_response(row) if row else None

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving API key: {str(e)}")
    finally:
        await conn.close()


async def get_all_credentials(tenant_id: Optional[str] = None) -> List[ApiKeyResponse]:
    """Get all API keys, optionally filtered by tenant_id"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        if tenant_id:
            await cursor.execute(
                "SELECT * FROM credentials WHERE tenant_id = ?", (tenant_id,)
            )
        else:
            await cursor.execute("SELECT * FROM credentials")

        rows = await cursor.fetchall()
        return [_row_to_response(row) for row in rows]

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving API keys: {str(e)}")
    finally:
        await conn.close()


async def update_api_key(key_id: str, api_key_update: ApiKeyUpdate) -> ApiKeyResponse:
    """Update API key by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute("SELECT * FROM credentials WHERE id = ?", (key_id,))
        existing = await cursor.fetchone()

        if not existing:
            raise HTTPException(status_code=404, detail="API key not found")

        update_fields = []
        values = []

        if api_key_update.api_key is not None:
            update_fields.append("api_key = ?")
            values.append(api_key_update.api_key)
        if api_key_update.provider is not None:
            update_fields.append("provider = ?")
            values.append(api_key_update.provider)
        if api_key_update.connection_url is not None:
            update_fields.append("connection_url = ?")
            values.append(api_key_update.connection_url)
        if api_key_update.tenant_id is not None:
            update_fields.append("tenant_id = ?")
            values.append(api_key_update.tenant_id)

        if not update_fields:
            return _row_to_response(existing)

        values.append(key_id)
        query = f"UPDATE credentials SET {', '.join(update_fields)} WHERE id = ?"
        await cursor.execute(query, values)
        await conn.commit()

        return await get_api_key_by_id(key_id)

    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error updating API key: {str(e)}")
    finally:
        await conn.close()


async def delete_api_key(key_id: str) -> None:
    """Delete API key by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()

    try:
        await cursor.execute("SELECT id FROM credentials WHERE id = ?", (key_id,))
        if not await cursor.fetchone():
            raise HTTPException(status_code=404, detail="API key not found")

        await cursor.execute("DELETE FROM credentials WHERE id = ?", (key_id,))
        await conn.commit()

    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error deleting API key: {str(e)}")
    finally:
        await conn.close()


def _row_to_response(row) -> ApiKeyResponse:
    """Convert database row to ApiKeyResponse"""
    return ApiKeyResponse(
        id=row["id"],
        api_key=row["api_key"],
        provider=row["provider"],
        connection_url=row["connection_url"],
        tenant_id=row["tenant_id"],
    )