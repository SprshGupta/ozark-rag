from abc import ABC, abstractmethod
import os
from typing import Optional

from pydantic import BaseModel


class ApiKeyCreate(BaseModel):
    api_key: str
    provider: str
    connection_url: Optional[str] = None
    tenant_id: str


class ApiKeyUpdate(BaseModel):
    api_key: Optional[str] = None
    provider: Optional[str] = None
    connection_url: Optional[str] = None
    tenant_id: Optional[str] = None


class ApiKeyResponse(BaseModel):
    id: str
    api_key: str
    provider: str
    connection_url: Optional[str] = None
    tenant_id: str


# ---------------------------------------------------------------------------
# Abstract base — each provider subclass owns exactly one env var name
# ---------------------------------------------------------------------------
class ProviderKeyHandler(ABC):
    @property
    @abstractmethod
    def env_var(self) -> str:
        """The environment variable name this provider uses."""
        ...

    def set_key(self, api_key: str) -> None:
        os.environ[self.env_var] = api_key


# ---------------------------------------------------------------------------
# Concrete providers
# ---------------------------------------------------------------------------
class OpenAIKeyHandler(ProviderKeyHandler):
    @property
    def env_var(self) -> str:
        return "OPENAI_API_KEY"


class AnthropicKeyHandler(ProviderKeyHandler):
    @property
    def env_var(self) -> str:
        return "ANTHROPIC_API_KEY"


# ---------------------------------------------------------------------------
# Registry — add new providers here without touching the route
# ---------------------------------------------------------------------------
_PROVIDER_REGISTRY: dict[str, ProviderKeyHandler] = {
    "openai": OpenAIKeyHandler(),
    "anthropic": AnthropicKeyHandler()
}