import aiosqlite
from typing import Optional
from config.config import DBConfig


async def get_sqlite_connection(db_path: Optional[str] = None):
    """
    Returns an aiosqlite connection to the specified database file.
    Raises a ValueError if no db_path is provided.
    """
    if not db_path:
        db_path = DBConfig.SQLite.DB_PATH
    if not db_path:
        raise ValueError("db_path must be provided for SQLite connection.")
    conn = await aiosqlite.connect(db_path)
    conn.row_factory = aiosqlite.Row  # Enable column access by name
    await conn.execute("PRAGMA foreign_keys = ON")  # Enforce FK constraints
    return conn


async def init_database(db_path: Optional[str] = None):
    """
    Initialize database tables for tenants, users, and agents.
    """
    conn = await get_sqlite_connection(db_path)
    try:
        cursor = await conn.cursor()

        async def ensure_columns(table: str, column_defs):
            """Add any missing columns to an existing table schema."""
            await cursor.execute(f"PRAGMA table_info({table})")
            existing = {row["name"] for row in await cursor.fetchall()}
            for col_name, col_def in column_defs:
                if col_name not in existing:
                    await cursor.execute(f"ALTER TABLE {table} ADD COLUMN {col_def}")
        
        # Create tenants table
        await cursor.execute("""
            CREATE TABLE IF NOT EXISTS tenants (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                title TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                mobile TEXT NOT NULL,
                domain TEXT NOT NULL,
                slug TEXT,
                description TEXT,
                created_by TEXT,
                is_active INTEGER DEFAULT 1,
                settings TEXT,  -- JSON string
                db_config TEXT,  -- JSON string
                ingestion_config TEXT,  -- JSON string
                search_config TEXT,  -- JSON string
                storage_config TEXT,  -- JSON string
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Ensure tenants table has latest columns (for existing DBs)
        await ensure_columns("tenants", [
            ("slug", "slug TEXT"),
            ("description", "description TEXT"),
            ("created_by", "created_by TEXT"),
            ("is_active", "is_active INTEGER DEFAULT 1"),
            ("settings", "settings TEXT"),
            ("db_config", "db_config TEXT"),
            ("ingestion_config", "ingestion_config TEXT"),
            ("search_config", "search_config TEXT"),
            ("storage_config", "storage_config TEXT"),
            ("created_at", "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"),
            ("updated_at", "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"),
        ])
        
        # Create users table
        await cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                mobile TEXT NOT NULL,
                password TEXT NOT NULL,
                role TEXT NOT NULL,
                tenant_id TEXT,
                is_active INTEGER DEFAULT 1,
                last_login TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE SET NULL
            )
        """)

        # Ensure users table has expected columns (noop if already present)
        await ensure_columns("users", [
            ("id", "id TEXT PRIMARY KEY"),
            ("name", "name TEXT NOT NULL"),
            ("email", "email TEXT NOT NULL UNIQUE"),
            ("mobile", "mobile TEXT NOT NULL"),
            ("password", "password TEXT NOT NULL"),
            ("role", "role TEXT NOT NULL"),
            ("tenant_id", "tenant_id TEXT"),
            ("is_active", "is_active INTEGER DEFAULT 1"),
            ("last_login", "last_login TIMESTAMP"),
            ("created_at", "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"),
            ("updated_at", "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"),
        ])
        
        # Create agents table
        await cursor.execute("""
            CREATE TABLE IF NOT EXISTS agents (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                name TEXT NOT NULL,
                domain TEXT,
                category TEXT,
                document_ingestions_count INTEGER DEFAULT 0,
                description TEXT,
                type TEXT,
                status TEXT,
                owner_user_id TEXT,
                owner TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_run TIMESTAMP,
                success_rate REAL DEFAULT 0,
                latency REAL DEFAULT 0,
                total_requests INTEGER DEFAULT 0,
                average_cost_per_request REAL DEFAULT 0.0,
                average_time_to_first_token_per_request REAL DEFAULT 0.0,
                average_latency REAL DEFAULT 0.0,
                tags TEXT,       -- JSON list
                metadata TEXT,   -- JSON dict
                logo_url TEXT,
                deployment TEXT, -- JSON list
                document_ids TEXT, -- JSON list
                starter_questions TEXT, -- JSON list
                vector_db TEXT, -- JSON string
                prompts TEXT, -- JSON string
                llm_provider TEXT, -- JSON string
                embedding_provider TEXT, -- JSON string
                llm_routing TEXT, -- "true" or "false"
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE
            )
        """)

        # Ensure agents table has expected columns (for existing DBs)
        await ensure_columns("agents", [
            ("tenant_id", "tenant_id TEXT NOT NULL"),
            ("name", "name TEXT NOT NULL"),
            ("domain", "domain TEXT"),
            ("category", "category TEXT"),
            ("document_ingestions_count", "document_ingestions_count INTEGER DEFAULT 0"),
            ("description", "description TEXT"),
            ("type", "type TEXT"),
            ("status", "status TEXT"),
            ("owner_user_id", "owner_user_id TEXT"),
            ("owner", "owner TEXT"),
            ("created_at", "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"),
            ("updated_at", "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"),
            ("last_run", "last_run TIMESTAMP"),
            ("success_rate", "success_rate REAL DEFAULT 0"),
            ("latency", "latency REAL DEFAULT 0"),
            ("total_requests", "total_requests INTEGER DEFAULT 0"),
            ("average_cost_per_request", "average_cost_per_request REAL DEFAULT 0.0"),
            ("average_time_to_first_token_per_request", "average_time_to_first_token_per_request REAL DEFAULT 0.0"),
            ("average_latency", "average_latency REAL DEFAULT 0.0"),
            ("tags", "tags TEXT"),
            ("metadata", "metadata TEXT"),
            ("logo_url", "logo_url TEXT"),
            ("deployment", "deployment TEXT"),
            ("document_ids", "document_ids TEXT"),
            ("starter_questions", "starter_questions TEXT"),
            ("vector_db", "vector_db TEXT"),
            ("prompts", "prompts TEXT"),
            ("llm_provider", "llm_provider TEXT"),
            ("embedding_provider", "embedding_provider TEXT"),
            ("llm_routing", "llm_routing TEXT"),
        ])

        # # Create tokens table for auth
        # await cursor.execute("""
        #     CREATE TABLE IF NOT EXISTS tokens (
        #         token TEXT PRIMARY KEY,
        #         user_id TEXT NOT NULL,
        #         expires_at REAL NOT NULL,
        #         created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        #         FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        #     )
        # """)
        
        # Create data_sources table
        await cursor.execute("""
            CREATE TABLE IF NOT EXISTS data_sources (
                source_id TEXT PRIMARY KEY,
                source_url TEXT,
                source_type TEXT NOT NULL,
                document_type TEXT,
                tenant_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL,
                created_by TEXT,
                media_urls TEXT,
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE,
                FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
            )
        """)

        # Ensure data_sources table has expected columns
        await ensure_columns("data_sources", [
            ("source_id", "source_id TEXT PRIMARY KEY"),
            ("source_url", "source_url TEXT"),
            ("source_type", "source_type TEXT NOT NULL"),
            ("document_type", "document_type TEXT"),
            ("tenant_id", "tenant_id TEXT NOT NULL"),
            ("agent_id", "agent_id TEXT NOT NULL"),
            ("status", "status TEXT NOT NULL"),
            ("created_at", "created_at TIMESTAMP NOT NULL"),
            ("created_by", "created_by TEXT"),
            ("media_urls", "media_urls TEXT"),
        ])

        # Create ingestions table
        await cursor.execute("""
            CREATE TABLE IF NOT EXISTS ingestions (
                ingest_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                status TEXT NOT NULL,
                progress INTEGER DEFAULT 0,
                stages TEXT NOT NULL,  -- JSON string
                vector_db TEXT,  -- JSON string
                error TEXT,
                created_at TIMESTAMP NOT NULL,
                updated_at TIMESTAMP NOT NULL,
                created_by TEXT,
                FOREIGN KEY (source_id) REFERENCES data_sources(source_id) ON DELETE CASCADE,
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE,
                FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
            )
        """)

        # Ensure ingestions table has expected columns
        await ensure_columns("ingestions", [
            ("ingest_id", "ingest_id TEXT PRIMARY KEY"),
            ("source_id", "source_id TEXT NOT NULL"),
            ("tenant_id", "tenant_id TEXT NOT NULL"),
            ("agent_id", "agent_id TEXT NOT NULL"),
            ("status", "status TEXT NOT NULL"),
            ("progress", "progress INTEGER DEFAULT 0"),
            ("stages", "stages TEXT NOT NULL"),
            ("vector_db", "vector_db TEXT"),
            ("error", "error TEXT"),
            ("created_at", "created_at TIMESTAMP NOT NULL"),
            ("updated_at", "updated_at TIMESTAMP NOT NULL"),
            ("created_by", "created_by TEXT"),
        ])
        
        # Create deployments table
        await cursor.execute("""
            CREATE TABLE IF NOT EXISTS deployments (
                deployment_id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                status TEXT DEFAULT 'active',
                url TEXT,
                slug TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                is_public INTEGER DEFAULT 1,
                require_auth INTEGER DEFAULT 0,
                allowed_users TEXT,  -- JSON list
                allowed_organizations TEXT,  -- JSON list
                access_token TEXT,
                FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE,
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE
            )
        """)

        # Create agent_metrics table (single table for all cost records per agent)
        await cursor.execute("""
            CREATE TABLE IF NOT EXISTS agent_metrics (
                id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                tenant_id TEXT,
                operation_type TEXT NOT NULL,
                src_id TEXT,
                ip_token INTEGER NOT NULL DEFAULT 0,
                op_token INTEGER NOT NULL DEFAULT 0,
                ip_cost REAL NOT NULL DEFAULT 0.0,
                op_cost REAL NOT NULL DEFAULT 0.0,
                total_cost REAL NOT NULL DEFAULT 0.0,
                model TEXT NOT NULL DEFAULT '',
                req_count INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
            )
        """)

        # Ensure agent_metrics table has expected columns
        await ensure_columns("agent_metrics", [
            ("num_api_calls", "num_api_calls INTEGER NOT NULL DEFAULT 0"),
        ])

        # Ensure deployments table has expected columns
        await ensure_columns("deployments", [
            ("deployment_id", "deployment_id TEXT PRIMARY KEY"),
            ("agent_id", "agent_id TEXT NOT NULL"),
            ("tenant_id", "tenant_id TEXT NOT NULL"),
            ("name", "name TEXT NOT NULL"),
            ("description", "description TEXT DEFAULT ''"),
            ("status", "status TEXT DEFAULT 'active'"),
            ("url", "url TEXT"),
            ("slug", "slug TEXT NOT NULL"),
            ("created_at", "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"),
            ("is_public", "is_public INTEGER DEFAULT 1"),
            ("require_auth", "require_auth INTEGER DEFAULT 0"),
            ("allowed_users", "allowed_users TEXT"),
            ("allowed_organizations", "allowed_organizations TEXT"),
            ("access_token", "access_token TEXT"),
        ])

        # Ensure agent_metrics table has expected columns
        await ensure_columns("agent_metrics", [
            ("id", "id TEXT PRIMARY KEY"),
            ("agent_id", "agent_id TEXT NOT NULL"),
            ("tenant_id", "tenant_id TEXT"),
            ("operation_type", "operation_type TEXT NOT NULL"),
            ("src_id", "src_id TEXT"),
            ("ip_token", "ip_token INTEGER NOT NULL DEFAULT 0"),
            ("op_token", "op_token INTEGER NOT NULL DEFAULT 0"),
            ("ip_cost", "ip_cost REAL NOT NULL DEFAULT 0.0"),
            ("op_cost", "op_cost REAL NOT NULL DEFAULT 0.0"),
            ("total_cost", "total_cost REAL NOT NULL DEFAULT 0.0"),
            ("model", "model TEXT NOT NULL DEFAULT ''"),
            ("req_count", "req_count INTEGER NOT NULL DEFAULT 1"),
            ("created_at", "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"),
        ])

        # Create credentials table
        await cursor.execute("""
            CREATE TABLE IF NOT EXISTS credentials (
                id TEXT PRIMARY KEY,
                api_key TEXT NOT NULL,
                provider TEXT NOT NULL,
                connection_url TEXT,
                tenant_id TEXT NOT NULL,
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE
            )
        """)

        # Ensure credentials table has expected columns
        await ensure_columns("credentials", [
            ("id", "id TEXT PRIMARY KEY"),
            ("api_key", "api_key TEXT NOT NULL"),
            ("provider", "provider TEXT NOT NULL"),
            ("connection_url", "connection_url TEXT"),
            ("tenant_id", "tenant_id TEXT NOT NULL"),
        ])

        # Create feedback table
        await cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                username TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                message_id TEXT NOT NULL,
                query TEXT NOT NULL,
                response TEXT NOT NULL,
                rating TEXT NOT NULL,
                category TEXT,
                comment TEXT,
                sources_used TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
            )
        """)

        # Ensure feedback table has expected columns
        await ensure_columns("feedback", [
            ("id", "id TEXT PRIMARY KEY"),
            ("user_id", "user_id TEXT NOT NULL"),
            ("username", "username TEXT NOT NULL"),
            ("agent_id", "agent_id TEXT NOT NULL"),
            ("conversation_id", "conversation_id TEXT NOT NULL"),
            ("message_id", "message_id TEXT NOT NULL"),
            ("query", "query TEXT NOT NULL"),
            ("response", "response TEXT NOT NULL"),
            ("rating", "rating TEXT NOT NULL"),
            ("category", "category TEXT"),
            ("comment", "comment TEXT"),
            ("sources_used", "sources_used TEXT"),
            ("created_at", "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"),
        ])

        # Create indexes
        await cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_credentials_name_unique ON credentials(provider, tenant_id)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_credentials_tenant_id ON credentials(tenant_id)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_users_tenant_id ON users(tenant_id)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_tenants_email ON tenants(email)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_data_sources_tenant_id ON data_sources(tenant_id)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_data_sources_agent_id ON data_sources(agent_id)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_ingestions_source_id ON ingestions(source_id)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_ingestions_tenant_id ON ingestions(tenant_id)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_ingestions_agent_id ON ingestions(agent_id)")
        await cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_deployments_agent_id_unique ON deployments(agent_id)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_deployments_slug ON deployments(slug)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_deployments_tenant_id ON deployments(tenant_id)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_agent_metrics_agent_id ON agent_metrics(agent_id)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_agent_metrics_operation_type ON agent_metrics(operation_type)")
        await cursor.execute("CREATE INDEX IF NOT EXISTS idx_agent_metrics_src_id ON agent_metrics(src_id)")
        # await cursor.execute("CREATE INDEX IF NOT EXISTS idx_tokens_user_id ON tokens(user_id)")
        
        await conn.commit()
    finally:
        await conn.close()
