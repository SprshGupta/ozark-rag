from typing import List, Optional

from fastapi import APIRouter, HTTPException, status

from app.utils.db.cache import cache_delete, cache_set, list_credentials
from schemas.credentials import ApiKeyCreate, ApiKeyUpdate, ApiKeyResponse
import utils.db.credentials as api_keys_db



router = APIRouter(prefix="/api-keys", tags=["api-keys"])


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/create", response_model=ApiKeyResponse)
async def create_api_key(api_key: ApiKeyCreate):
    """Upsert an API key: create if none exists for (tenant_id, provider), otherwise replace the existing one."""
    existing = await api_keys_db.get_api_key_by_tenant_and_provider(api_key.tenant_id, api_key.provider)
    if existing:
        update = ApiKeyUpdate(
            api_key=api_key.api_key,
            provider=api_key.provider,
            connection_url=api_key.connection_url,
            tenant_id=api_key.tenant_id,
        )
        result = await api_keys_db.update_api_key(existing.id, update)
    else:
        result = await api_keys_db.create_api_key(api_key)
    cache_set(result.id, result.tenant_id, result.provider, result.api_key, result.connection_url)
    return result


@router.get("/list", response_model=List[ApiKeyResponse])
async def list_api_keys(tenant_id: Optional[str] = None):
    """Retrieve all API keys from the in-memory cache, optionally filtered by tenant_id.
    Falls back to the database if the cache returns no results."""
    cached = list_credentials(tenant_id)
    if cached:
        return cached
    return await api_keys_db.get_all_credentials(tenant_id)


@router.post("/update", response_model=ApiKeyResponse)
async def update_api_key(api_key_update: ApiKeyCreate):
    """Update an existing API key by tenant_id and provider."""
    existing = await api_keys_db.get_api_key_by_tenant_and_provider(api_key_update.tenant_id, api_key_update.provider)
    if not existing:
        raise HTTPException(status_code=404, detail="API key not found")
    update = ApiKeyUpdate(
        api_key=api_key_update.api_key,
        provider=api_key_update.provider,
        connection_url=api_key_update.connection_url,
        tenant_id=api_key_update.tenant_id,
    )
    result = await api_keys_db.update_api_key(existing.id, update)
    cache_set(result.id, result.tenant_id, result.provider, result.api_key, result.connection_url)
    return result


@router.delete("/delete", status_code=status.HTTP_204_NO_CONTENT)
async def delete_api_key(api_key_data: ApiKeyCreate):
    """Delete an API key by tenant_id and provider."""
    existing = await api_keys_db.get_api_key_by_tenant_and_provider(api_key_data.tenant_id, api_key_data.provider)
    if not existing:
        raise HTTPException(status_code=404, detail="API key not found")
    await api_keys_db.delete_api_key(existing.id)
    cache_delete(api_key_data.tenant_id, api_key_data.provider)