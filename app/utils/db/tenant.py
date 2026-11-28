import json
import uuid
from typing import List, Optional
from fastapi import HTTPException
from utils.db.db_connection import get_sqlite_connection
from utils.db.json_utils import serialize_to_json, deserialize_from_json
from schemas.tenant import TenantCreate, TenantUpdate, TenantResponse, DBConfig, StorageConfig, IsActiveEnum


async def create_tenant(tenant: TenantCreate) -> TenantResponse:
    """Create a new tenant"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        # Check if email already exists
        await cursor.execute("SELECT id FROM tenants WHERE email = ?", (tenant.email,))
        if await cursor.fetchone():
            raise HTTPException(status_code=400, detail="Email already exists")
        
        tenant_id = str(uuid.uuid4())
        
        # Serialize JSON fields (handling Pydantic models)
        db_config_json = serialize_to_json(tenant.db_config)
        ingestion_config_json = serialize_to_json(tenant.ingestion_config)
        search_config_json = serialize_to_json(tenant.search_config)
        storage_config_json = serialize_to_json(tenant.storage_config)
        settings_json = serialize_to_json(tenant.settings)
        
        await cursor.execute("""
            INSERT INTO tenants (
                id, name, title, email, mobile, domain, slug, description, created_by, is_active,
                settings, db_config, ingestion_config, search_config, storage_config
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            tenant_id,
            tenant.name or "",  # Provide empty string default if None (DB requires NOT NULL)
            tenant.title or "",  # Provide empty string default if None (DB requires NOT NULL)
            tenant.email,
            tenant.mobile or "",  # Provide empty string default if None (DB requires NOT NULL)
            tenant.domain or "",  # Provide empty string default if None (DB requires NOT NULL)
            tenant.slug,
            tenant.description,
            tenant.created_by,
            tenant.is_active.value if tenant.is_active is not None else IsActiveEnum.ACTIVE.value,
            settings_json,
            db_config_json,
            ingestion_config_json,
            search_config_json,
            storage_config_json
        ))
        
        await conn.commit()
        
        # Return the created tenant
        return await get_tenant_by_id(tenant_id)
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error creating tenant: {str(e)}")
    finally:
        await conn.close()


async def get_tenant_by_id(tenant_id: str) -> TenantResponse:
    """Get tenant by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("SELECT * FROM tenants WHERE id = ?", (tenant_id,))
        row = await cursor.fetchone()
        
        if not row:
            raise HTTPException(status_code=404, detail="Tenant not found")
        
        return _row_to_tenant_response(row)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving tenant: {str(e)}")
    finally:
        await conn.close()


async def get_tenant_by_email(email: str) -> Optional[TenantResponse]:
    """Get tenant by email"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("SELECT * FROM tenants WHERE email = ?", (email,))
        row = await cursor.fetchone()
        
        if not row:
            return None
        
        return _row_to_tenant_response(row)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving tenant: {str(e)}")
    finally:
        await conn.close()


async def get_all_tenants() -> List[TenantResponse]:
    """Get all tenants"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        await cursor.execute("SELECT * FROM tenants ORDER BY created_at DESC")
        rows = await cursor.fetchall()
        
        return [_row_to_tenant_response(row) for row in rows]
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving tenants: {str(e)}")
    finally:
        await conn.close()


async def update_tenant(tenant_id: str, tenant_update: TenantUpdate) -> TenantResponse:
    """Update tenant by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        # Check if tenant exists
        await cursor.execute("SELECT * FROM tenants WHERE id = ?", (tenant_id,))
        existing = await cursor.fetchone()
        
        if not existing:
            raise HTTPException(status_code=404, detail="Tenant not found")
        
        # Check if email is being updated and already exists
        if tenant_update.email and tenant_update.email != existing["email"]:
            await cursor.execute("SELECT id FROM tenants WHERE email = ? AND id != ?", (tenant_update.email, tenant_id))
            if await cursor.fetchone():
                raise HTTPException(status_code=400, detail="Email already exists")
        
        # Build update query dynamically
        update_fields = []
        values = []
        
        if tenant_update.name is not None:
            update_fields.append("name = ?")
            values.append(tenant_update.name)
        if tenant_update.title is not None:
            update_fields.append("title = ?")
            values.append(tenant_update.title)
        if tenant_update.email is not None:
            update_fields.append("email = ?")
            values.append(tenant_update.email)
        if tenant_update.mobile is not None:
            update_fields.append("mobile = ?")
            values.append(tenant_update.mobile)
        if tenant_update.domain is not None:
            update_fields.append("domain = ?")
            values.append(tenant_update.domain)
        if tenant_update.slug is not None:
            update_fields.append("slug = ?")
            values.append(tenant_update.slug)
        if tenant_update.description is not None:
            update_fields.append("description = ?")
            values.append(tenant_update.description)
        if tenant_update.created_by is not None:
            update_fields.append("created_by = ?")
            values.append(tenant_update.created_by)
        if tenant_update.is_active is not None:
            update_fields.append("is_active = ?")
            values.append(tenant_update.is_active.value)
        if tenant_update.settings is not None:
            update_fields.append("settings = ?")
            values.append(serialize_to_json(tenant_update.settings))
        if tenant_update.db_config is not None:
            update_fields.append("db_config = ?")
            values.append(serialize_to_json(tenant_update.db_config))
        if tenant_update.ingestion_config is not None:
            update_fields.append("ingestion_config = ?")
            values.append(serialize_to_json(tenant_update.ingestion_config))
        if tenant_update.search_config is not None:
            update_fields.append("search_config = ?")
            values.append(serialize_to_json(tenant_update.search_config))
        if tenant_update.storage_config is not None:
            update_fields.append("storage_config = ?")
            values.append(serialize_to_json(tenant_update.storage_config))
        
        if not update_fields:
            # No fields to update, return existing tenant
            return _row_to_tenant_response(existing)
        
        update_fields.append("updated_at = CURRENT_TIMESTAMP")
        values.append(tenant_id)
        
        query = f"UPDATE tenants SET {', '.join(update_fields)} WHERE id = ?"
        await cursor.execute(query, values)
        
        await conn.commit()
        
        # Return updated tenant
        return await get_tenant_by_id(tenant_id)
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error updating tenant: {str(e)}")
    finally:
        await conn.close()


async def delete_tenant(tenant_id: str) -> None:
    """Delete tenant by ID"""
    conn = await get_sqlite_connection()
    cursor = await conn.cursor()
    
    try:
        # Check if tenant exists
        await cursor.execute("SELECT id FROM tenants WHERE id = ?", (tenant_id,))
        if not await cursor.fetchone():
            raise HTTPException(status_code=404, detail="Tenant not found")
        
        await cursor.execute("DELETE FROM tenants WHERE id = ?", (tenant_id,))
        await conn.commit()
    
    except HTTPException:
        await conn.rollback()
        raise
    except Exception as e:
        await conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error deleting tenant: {str(e)}")
    finally:
        await conn.close()


async def check_tenant_exists(tenant_id: str) -> bool:
    """Check if tenant exists in database"""
    try:
        await get_tenant_by_id(tenant_id)
        return True
    except HTTPException:
        return False
    except Exception:
        return False


def _row_to_tenant_response(row) -> TenantResponse:
    """Convert database row to TenantResponse"""
    # Deserialize JSON strings and convert to Pydantic models
    db_config = deserialize_from_json(row["db_config"], model_class=DBConfig, is_list=True)
    storage_config = deserialize_from_json(row["storage_config"], model_class=StorageConfig, is_list=True)
    ingestion_config = deserialize_from_json(row["ingestion_config"])
    search_config = deserialize_from_json(row["search_config"])
    settings = deserialize_from_json(row["settings"])
    
    # Convert is_active integer to IsActiveEnum
    is_active_value = row["is_active"]
    is_active_enum = None
    if is_active_value is not None:
        try:
            is_active_enum = IsActiveEnum(is_active_value)
        except (ValueError, TypeError):
            # If value doesn't match enum, default to ACTIVE
            is_active_enum = IsActiveEnum.ACTIVE
    
    # Safely access created_at and updated_at fields
    row_keys = list(row.keys()) if hasattr(row, 'keys') else []
    created_at = row["created_at"] if "created_at" in row_keys else None
    updated_at = row["updated_at"] if "updated_at" in row_keys else None
    
    return TenantResponse(
        id=row["id"],
        name=row["name"],
        title=row["title"],
        email=row["email"],
        mobile=row["mobile"],
        domain=row["domain"],
        slug=row["slug"],
        description=row["description"],
        created_by=row["created_by"],
        created_at=created_at,
        updated_at=updated_at,
        is_active=is_active_enum,
        settings=settings,
        db_config=db_config,
        ingestion_config=ingestion_config,
        search_config=search_config,
        storage_config=storage_config
    )

