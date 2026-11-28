import os

class DBConfig:
    class SQLite:
        DB_PATH = os.getenv('SQLite_DB_PATH')

    class Chroma:
        STORAGE_PATH = os.getenv("CHROMA_STORAGE_PATH", "app/db/chroma")
        # When HOST is set, connect to a remote Chroma server (HttpClient)
        # instead of the embedded PersistentClient.
        HOST = os.getenv("CHROMA_HOST")
        PORT = int(os.getenv("CHROMA_PORT", "8000"))


class TokenConfig:
    class Jwt:
        SECRET_KEY = os.getenv("JWT_SECRET_KEY")
        ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
        ACCESS_TOKEN_EXPIRE_DAYS = int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_DAYS", "30"))


class AppConfig:
    PORT = int(os.getenv("PORT", 8000))
    ALLOW_ORIGINS = os.getenv("ALLOW_ORIGINS", "[]")
    PYTHON_PATH = os.getenv("PYTHON_PATH")
    DEFAULT_SYSTEM_PROMPT = "You are a helpful AI assistant with access to a knowledge base."

class MCPConfig:
    DNS_REBINDING_PROTECTION = os.getenv("MCP_DNS_REBINDING_PROTECTION", "false").lower() in ("true", "1", "t")
    ALLOWED_HOSTS = os.getenv("MCP_ALLOWED_HOSTS", "")  # comma-separated, e.g. "localhost:*,127.0.0.1:*"
    ALLOWED_ORIGINS = os.getenv("MCP_ALLOWED_ORIGINS", "")  # comma-separated, e.g. "http://localhost:*"


class LLMConfig:
    class Provider:
        OPENAI = "openai"
        META_LLAMA = "meta-llama"
        UNISTACK = "unistack"

    class OpenAI:
        API_KEY = os.getenv("OPENAI_API_KEY")

    class LLMRouting:
        class OpenAI:
            LOWER = {'model': 'gpt-4o-mini', 'provider': 'openai'}
            MEDIUM = {'model': 'gpt-4o', 'provider': 'openai'}
            HIGH = {'model': 'gpt-5.2', 'provider': 'openai'}

        class UniStack:
            LOWER = {'model': 'intellirag-gpt-4o-mini', 'provider': 'unistack'}
            MEDIUM = {'model': 'intellirag-gpt-4o', 'provider': 'unistack'}
            HIGH = {'model': 'intellirag-gpt-5.2', 'provider': 'unistack'}


    class DefaultModelConfig:
        DEFAULT_MODEL_BY_PROVIDER = {
            "openai": "gpt-4o-mini",
            "meta-llama": "self-hosted",
            "unistack": "intellirag-gpt-5.2",
        }

    class MetaLlamaModelMap:
        MODEL_NAME_MAP = {
            "llama-3.3-70b-instruct": "self-hosted",
        }


class UniStackConfig:
    PROXY_BASE_URL = os.getenv("UNISTACK_PROXY_BASE_URL", "http://13.126.78.112:4000")
    PROXY_API_KEY = os.getenv("UNISTACK_PROXY_API_KEY")
    DEFAULT_LLM_MODEL = os.getenv("UNISTACK_DEFAULT_LLM_MODEL", "intellirag-gpt-5.2")
    DEFAULT_EMBEDDING_MODEL = os.getenv("UNISTACK_DEFAULT_EMBEDDING_MODEL", "intellirag-text-embedding-3-small")


class VisionLLMConfig:
    """Vision-capable model per LLM provider.
    Add new providers as nested classes as they become available.
    """
    class OpenAI:
        MODEL = "gpt-4o-mini"

    class UniStack:
        MODEL = "intellirag-gpt-4o-mini"


class StarterQuestionsConfig:
    """Lightweight model to use for starter question generation per LLM provider."""
    class OpenAI:
        MODEL = "gpt-4o-mini"

    class MetaLlama:
        MODEL = "llama-3.3-70b-instruct"

    class UniStack:
        MODEL = "intellirag-gpt-4o-mini"

    MODEL_BY_PROVIDER = {
        "openai": OpenAI.MODEL,
        "meta-llama": MetaLlama.MODEL,
        "unistack": UniStack.MODEL,
    }


class EmbeddingConfig:
    class Provider:
        OPENAI = "openai"
        BGE = "bge"
        UNISTACK = "unistack"


class StorageConfig:
    class PathConfig:
        DOCUMENTS_PATH = os.getenv("DOCUMENTS_PATH", "intellirag/documents")
        MEDIA_PATH = os.getenv("MEDIA_PATH", "intellirag/media")
    class Aws:
        AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
        AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
        AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
        DEFAULT_BUCKET = os.getenv("AWS_S3_BUCKET", "company-garden")


class DataExtractionConfig:
    PROCESS_IMAGES = os.getenv("PROCESS_IMAGES", "True").lower() in ("true", "1", "t")
    IMAGE_MIN_SIZE = int(os.getenv("IMAGE_MIN_SIZE", "100000"))  # in bytes
    MAX_PARALLEL_WORKERS = int(os.getenv("MAX_PARALLEL_WORKERS", "4"))
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    VISION_LLM_PROVIDER = os.getenv("VISION_LLM_PROVIDER", "openai")  # "openai" or "unistack"


class CeleryConfig:
    BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
    RESULT_BACKEND = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
    TASK_SERIALIZER = "json"
    ACCEPT_CONTENT = ["json"]
    RESULT_SERIALIZER = "json"
    TIMEZONE = "UTC"
    ENABLE_UTC = True
    TASK_TRACK_STARTED = True
    TASK_TIME_LIMIT = 30 * 60  # 30 minutes
    TASK_SOFT_TIME_LIMIT = 25 * 60  # 25 minutes
    WORKER_POOL = os.getenv("CELERY_WORKER_POOL", "solo")
    TASK_QUEUE = os.getenv("CELERY_TASK_QUEUE", "intellirag")


class TeamsConfig:
    APP_ID = os.getenv("TEAMS_APP_ID", os.getenv("MICROSOFT_APP_ID"))
    APP_PASSWORD = os.getenv("TEAMS_APP_PASSWORD", os.getenv("MICROSOFT_APP_PASSWORD"))

class Metrics:
   class Cost:
           UNISTACK_COST_URL = os.getenv("UNISTACK_COST_URL","http://k8s-intellim-intellim-fc00907fab-f14c8a546f35d05d.elb.ap-south-1.amazonaws.com/agent/monitor/69a160c64c6c89aa9e40cadd")
    