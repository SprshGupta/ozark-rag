"""
File-based in-memory cache for credentials.

Structure after population:
    {
        "<tenant_id>": {
            "<provider>": {
                "api_key": "...",
                "connection_url": "..."
            }
        }
    }

Usage:
    from app.utils.cache import populate_cache, get_credential

    populate_cache()                                    # load / refresh from DB
    cred = get_credential("tenant-123", "openai")       # {"api_key": ..., "connection_url": ...}
"""

import json
import os
from typing import Optional
from app.utils.base_utils import load_credentials_cache

_CACHE_FILE = os.path.join(os.path.dirname(__file__), "credentials.json")

# In-memory store — keyed by tenant_id → provider → {api_key, connection_url}
_credentials: dict = {}


async def populate_cache() -> None:
    """Load (or reload) all credentials from the SQLite DB into the in-memory cache."""
    global _credentials
    _credentials = await load_credentials_cache()


def get_credential(tenant_id: str, provider: str) -> Optional[dict]:
    """Return the cached credential dict for a (tenant_id, provider) pair, or None."""
    return _credentials.get(tenant_id, {}).get(provider)


def get_api_key(tenant_id: str, provider: str) -> Optional[str]:
    """Return the cached API key for a (tenant_id, provider) pair, or None."""
    cred = get_credential(tenant_id, provider)
    return cred.get("api_key") if cred else None


def get_connection_url(tenant_id: str, provider: str) -> Optional[str]:
    """Return the cached connection URL for a (tenant_id, provider) pair, or None."""
    cred = get_credential(tenant_id, provider)
    return cred.get("connection_url") if cred else None


def get_all() -> dict:
    """Return the full credentials cache dict."""
    return _credentials


def cache_set(id: str, tenant_id: str, provider: str, api_key: str, connection_url: Optional[str]) -> None:
    """Insert or replace a single credential entry in the in-memory cache."""
    _credentials.setdefault(tenant_id, {})[provider] = {
        "id": id,
        "api_key": api_key,
        "connection_url": connection_url,
    }


def cache_delete(tenant_id: str, provider: str) -> None:
    """Remove a credential entry from the in-memory cache."""
    if tenant_id in _credentials:
        _credentials[tenant_id].pop(provider, None)
        if not _credentials[tenant_id]:
            del _credentials[tenant_id]


def list_credentials(tenant_id: Optional[str] = None) -> list:
    """Return a flat list of credential dicts from the cache.

    Each item contains: id, tenant_id, provider, api_key, connection_url.
    Optionally filtered by tenant_id.
    """
    results = []
    if tenant_id and tenant_id not in _credentials:
        return results
    tenants = {tenant_id: _credentials[tenant_id]} if tenant_id else _credentials
    for tid, providers in tenants.items():
        for provider, data in providers.items():
            results.append({
                "id": data["id"],
                "tenant_id": tid,
                "provider": provider,
                "api_key": data["api_key"],
                "connection_url": data.get("connection_url"),
            })
    return results
