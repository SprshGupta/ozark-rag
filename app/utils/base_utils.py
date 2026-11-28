from typing import Optional, Tuple
import base64
import os
import re
import uuid
import aiosqlite

from app.config.config import DBConfig, LLMConfig
from app.utils.crypto import decrypt


def is_valid_uuid(uuid_string: str) -> bool:
    """
    Validate if a string is a valid UUID.
    
    Args:
        uuid_string: String to validate as UUID
        
    Returns:
        True if the string is a valid UUID, False otherwise
    """
    try:
        uuid.UUID(uuid_string)
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def generate_slug_from_name(name: str) -> str:
    """
    Generate a URL-friendly slug from a name.
    
    Args:
        name: The name to convert to a slug
        
    Returns:
        A URL-friendly slug string
    """
    if not name:
        return ""
    
    # Convert to lowercase
    slug = name.lower()
    
    # Replace spaces and underscores with hyphens
    slug = re.sub(r'[\s_]+', '-', slug)
    
    # Remove all non-alphanumeric characters except hyphens
    slug = re.sub(r'[^a-z0-9\-]', '', slug)
    
    # Replace multiple consecutive hyphens with a single hyphen
    slug = re.sub(r'-+', '-', slug)
    
    # Remove leading and trailing hyphens
    slug = slug.strip('-')
    
    # If slug is empty after processing, use a default
    if not slug:
        slug = "deployment"
    
    return slug


def _is_base64_data(value: str) -> bool:
    if not value:
        return False
    if value.startswith("data:"):
        return True
    return not value.startswith("http://") and not value.startswith("https://")


def _mime_to_extension(mime_type: str) -> Optional[str]:
    if not mime_type:
        return None
    mime_type = mime_type.lower()
    mapping = {
        "image/jpeg": "jpg",
        "image/jpg": "jpg",
        "image/png": "png",
        "image/gif": "gif",
        "image/webp": "webp",
        "image/svg+xml": "svg",
    }
    return mapping.get(mime_type)


def _decode_base64_image(data: str) -> Tuple[bytes, str]:
    if data.startswith("data:"):
        # The data string has the format "data:[<mime-type>][;base64],<base64-data>"
        header, b64_data = data.split(",", 1)  # Split the string into header and actual base64 data
        # Extract the mime type from the header (between "data:" and ";")
        mime_type = header.split(";")[0].split(":", 1)[1]
        # Get the file extension based on the mime type (e.g., "image/png" -> "png")
        extension = _mime_to_extension(mime_type)
    else:
        b64_data = data
        extension = None

    image_bytes = base64.b64decode(b64_data)

    if not extension:
        if image_bytes.lstrip().startswith(b"<svg"):
            extension = "svg"

    if not extension:
        extension = "png"

    return image_bytes, extension

def _query_credential(tenant_id: str, provider: str) -> Optional[dict]:
    """Fetch a credential for the given tenant and provider from the in-memory cache."""
    import app.utils.db.cache as _cache
    return _cache.get_credential(tenant_id, provider)


def resolve_llama_url(tenant_id: Optional[str] = None) -> Optional[str]:
    """Resolve the Meta Llama connection URL.

    Checks the credentials table for a tenant-specific connection URL first,
    then falls back to LLAMA_BASE_URL from the global environment.
    """

    if tenant_id:
        cred = _query_credential(tenant_id, "meta-llama")
        if cred and cred.get("connection_url"):
            return decrypt(cred["connection_url"])

    return os.getenv("LLAMA_BASE_URL")


async def load_credentials_cache() -> dict:
    """Async load of all rows from the credentials table into a nested dict.

    Returns a dict structured as:
        {
            "<tenant_id>": {
                "<provider>": {
                    "api_key": "...",
                    "connection_url": "..."
                }
            }
        }

    Returns an empty dict if the DB path is not configured or a read error occurs.
    """
    db_path = DBConfig.SQLite.DB_PATH
    if not db_path:
        return {}
    try:
        async with aiosqlite.connect(db_path) as conn:
            conn.row_factory = aiosqlite.Row
            async with conn.execute(
                "SELECT id, tenant_id, provider, api_key, connection_url FROM credentials"
            ) as cursor:
                rows = await cursor.fetchall()
    except Exception:
        return {}

    cache: dict = {}
    for row in rows:
        tenant_id = row["tenant_id"]
        provider = row["provider"]
        cache.setdefault(tenant_id, {})[provider] = {
            "id": row["id"],
            "api_key": row["api_key"],
            "connection_url": row["connection_url"],
        }
    return cache


def resolve_api_key(provider: str, tenant_id: Optional[str] = None) -> Optional[str]:
    """Resolve an API key for the given provider.
        Checks the credentials table for a tenant-specific key first, then falls
        back to the global environment variable.
    """
    if provider == LLMConfig.Provider.OPENAI:
        env_key = "OPENAI_API_KEY"
    elif provider == LLMConfig.Provider.UNISTACK:
        env_key = "UNISTACK_PROXY_API_KEY"
    else:
        return None


    if tenant_id:
        cred = _query_credential(tenant_id, provider)
        if cred and cred.get("api_key"):
            return decrypt(cred["api_key"])

    return os.getenv(env_key)

