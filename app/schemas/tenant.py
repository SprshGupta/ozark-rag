from typing import Any, Dict, Optional, List, Union
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, EmailStr


class StorageProvider(str, Enum):
    AWS_S3 = "aws_s3"
    GOOGLE_CLOUD_STORAGE = "google_cloud_storage"
    AZURE = "azure_blob_storage"


class DBCategory(str, Enum):
    RELATIONAL = "RELATIONAL"      # SQL/ACID, tabular schema
    VECTOR = "VECTOR"              # high-dimensional embeddings + ANN indexes
    DOCUMENT = "DOCUMENT"          # JSON/BSON docs, flexible schema
    KEY_VALUE = "KEY_VALUE"        # simple KV stores
    GRAPH = "GRAPH"                # nodes & edges
    TIME_SERIES = "TIME_SERIES"    # time-indexed metrics/events
    COLUMNAR = "COLUMNAR"          # Analytical DBs
    WIDE_COLUMN = "WIDE_COLUMN"    # Column-family stores
    SEARCH = "SEARCH"              # Full-text search engines
    MULTI_MODEL = "MULTI_MODEL"    # Hybrid DBs


class DBEngine(str, Enum):
    # Relational Databases
    MYSQL = "MySQL"
    POSTGRESQL = "PostgreSQL"
    SQLITE = "SQLite"
    ORACLE = "Oracle"
    SQLSERVER = "SQL Server"
    MARIADB = "MariaDB"
    # Document Databases
    MONGODB = "MongoDB"
    COUCHDB = "CouchDB"
    # Key-Value Stores
    REDIS = "Redis"
    DYNAMODB = "DynamoDB"
    # Graph Databases
    NEO4J = "Neo4j"
    JANUSGRAPH = "JanusGraph"
    # Time-Series Databases
    INFLUXDB = "InfluxDB"
    TIMESCALEDB = "TimescaleDB"
    # Columnar / Wide-Column
    CASSANDRA = "Cassandra"
    HBASE = "HBase"
    CLICKHOUSE = "ClickHouse"
    # Search Engines
    ELASTICSEARCH = "Elasticsearch"
    OPENSEARCH = "OpenSearch"
    # Vector Databases
    PINECONE = "Pinecone"
    WEAVIATE = "Weaviate"
    MILVUS = "Milvus"
    CHROMADB = "ChromaDB"
    # Multi-Model
    ARANGODB = "ArangoDB"


class StorageConfig(BaseModel):
    provider: StorageProvider
    bucket_name: Optional[str] = None
    credentials: Optional[Dict[str, Any]] = None
    region: Optional[str] = None
    extra: Optional[Dict[str, Any]] = None  # For provider-specific parameters

    
class DBCredentials(BaseModel):
    username: str
    password: str
    host: Optional[str] = None
    port: Optional[int] = None
    database: Optional[str] = None
    extra: Optional[Dict[str, Any]] = None


class DBConfig(BaseModel):
    name: str
    category: DBCategory
    engine: DBEngine
    credentials: DBCredentials

class IsActiveEnum(int, Enum):
    INACTIVE = 0
    ACTIVE = 1

class TenantCreate(BaseModel):
    name: Optional[str] = None
    title: Optional[str] = None
    email: EmailStr
    mobile: Optional[str] = None
    domain: Optional[str] = None
    slug: Optional[str] = None
    description: Optional[str] = None
    created_by: Optional[str] = None
    is_active: Optional[IsActiveEnum] = IsActiveEnum.ACTIVE
    settings: Optional[Dict[str, Any]] = None
    db_config: Optional[List[DBConfig]] = None
    ingestion_config: Optional[Dict[str, Any]] = None
    search_config: Optional[Dict[str, Any]] = None
    storage_config: Optional[List[StorageConfig]] = None  # List of storage configs


class TenantUpdate(BaseModel):
    name: Optional[str] = None
    title: Optional[str] = None
    email: Optional[EmailStr] = None
    mobile: Optional[str] = None
    domain: Optional[str] = None
    slug: Optional[str] = None
    description: Optional[str] = None
    created_by: Optional[str] = None
    is_active: Optional[IsActiveEnum] = None
    settings: Optional[Dict[str, Any]] = None
    db_config: Optional[List[DBConfig]] = None
    ingestion_config: Optional[Dict[str, Any]] = None
    search_config: Optional[Dict[str, Any]] = None
    storage_config: Optional[List[StorageConfig]] = None  # List of storage configs


class TenantResponse(BaseModel):
    id: str
    name: str
    title: str
    email: str
    mobile: str
    domain: str
    slug: Optional[str] = None
    description: Optional[str] = None
    created_by: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    is_active: Optional[IsActiveEnum] = None
    # settings: Optional[Dict[str, Any]] = None
    db_config: Optional[List[DBConfig]] = None
    ingestion_config: Optional[Dict[str, Any]] = None
    search_config: Optional[Dict[str, Any]] = None
    storage_config: Optional[List[StorageConfig]] = None  # List of storage configs
