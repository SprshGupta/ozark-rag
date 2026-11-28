# =============================================================================
# WHY DIRECT CODE (NOT WHEEL)
#
# The wheel approach is skipped because:
#   1. No pyproject.toml — wheel packaging requires restructuring all imports.
#   2. app/main.py does sys.path.insert(0, PYTHON_PATH) at startup, which
#      conflicts with an installed-package model.
#   3. Imports mix cwd-relative and app.* resolution — breaks under pip install.
#
# What we DO take from the wheel pattern:
#   • Separate dependency-builder stage (build tools never reach the final image)
#   • Model pre-warming (BGE / sentence-transformers, opt-in via build arg)
#   • gunicorn + UvicornWorker (proper process manager, graceful shutdown,
#     worker recycling to cap memory growth from ML models)
#   • PYTHONFAULTHANDLER + PYTHONHASHSEED (crash diagnostics + hash security)
# =============================================================================


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Dependency & Browser Builder
# Compiles C-extension wheels and creates an isolated venv. Downloads the
# Chromium browser. Build tools are NOT present in the final image.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS dependency-builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PLAYWRIGHT_BROWSERS_PATH=/opt/playwright \
    SENTENCE_TRANSFORMERS_HOME=/opt/models \
    HF_HOME=/opt/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .

# --prefer-binary: prefer pre-compiled wheels over source builds.
# Avoids compiling heavy packages (opencv, sentence-transformers) from source.
# gunicorn is added here (not in requirements.txt) to keep dev deps separate.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir --prefer-binary -r requirements.txt \
    && /opt/venv/bin/pip install --no-cache-dir gunicorn==23.0.0

# Download only Chromium (skip Firefox / WebKit — unused by this app)
RUN /opt/venv/bin/playwright install chromium

# Always create cache dirs so the COPY steps in the runtime stage never fail,
# regardless of whether PRELOAD_EMBED_MODEL is set.
RUN mkdir -p /opt/models /opt/huggingface

# Optional: pre-warm a local embedding model to eliminate download cold starts.
# The default provider is OpenAI (API-based — nothing to pre-download).
# To bake in BGE: docker build --build-arg PRELOAD_EMBED_MODEL=BAAI/bge-large-en-v1.5 .
ARG PRELOAD_EMBED_MODEL=""
RUN if [ -n "$PRELOAD_EMBED_MODEL" ]; then \
        /opt/venv/bin/python -c \
          "from sentence_transformers import SentenceTransformer; \
           SentenceTransformer('$PRELOAD_EMBED_MODEL', cache_folder='/opt/models'); \
           print('Model pre-warm complete:', '$PRELOAD_EMBED_MODEL')"; \
    fi


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Runtime Image
# Lean final image: no compiler, no pip cache, no source trees.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="IntelliRAG" \
      org.opencontainers.image.description="Multi-tenant RAG platform" \
      org.opencontainers.image.source="https://github.com/whilter-ai/intellirag"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PYTHONHASHSEED=random \
    PATH="/opt/venv/bin:$PATH" \
    PYTHON_PATH=/intellirag \
    PLAYWRIGHT_BROWSERS_PATH=/opt/playwright \
    SENTENCE_TRANSFORMERS_HOME=/opt/models \
    HF_HOME=/opt/huggingface \
    WEB_CONCURRENCY=2 \
    LOG_LEVEL=info \
    PYTHONPATH=/intellirag

# Copy the venv first — the playwright binary it contains is needed by
# "playwright install-deps chromium" below.
COPY --from=dependency-builder /opt/venv /opt/venv

# Runtime system libraries:
#   libgl1 / libglib2.0-0  — opencv-python
#   libgomp1               — sentence-transformers (OpenMP threading)
#   tesseract-ocr          — pytesseract OCR
#   curl                   — HEALTHCHECK probe
# playwright install-deps resolves Chromium's OS library list automatically,
# handling Debian version differences (e.g. libasound2 vs libasound2t64).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        tesseract-ocr \
        curl \
        ffmpeg \
        libavcodec-extra \
    && playwright install-deps chromium \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Non-root service account: no home dir, no interactive login shell.
RUN groupadd --gid 1001 appgroup \
    && useradd --uid 1001 --gid 1001 \
               --no-create-home \
               --shell /sbin/nologin \
               appuser

# Playwright browser binaries — owned by appuser so the worker process can exec them
COPY --from=dependency-builder --chown=appuser:appgroup \
     /opt/playwright /opt/playwright

# Pre-warmed model caches — root-owned (read-only at runtime is intentional)
COPY --from=dependency-builder /opt/models      /opt/models
COPY --from=dependency-builder /opt/huggingface /opt/huggingface

WORKDIR /intellirag

COPY --chown=appuser:appgroup app/ ./app/

# app/db is written to at runtime (ChromaDB).
# Mount a named volume over this path in production to persist data.
RUN mkdir -p app/db && chown -R appuser:appgroup app/db

USER appuser

WORKDIR /intellirag/app

EXPOSE 8000

# 60 s start-period absorbs LLM client + vector store + DB init at startup.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# gunicorn as the production process manager:
#   UvicornWorker     — ASGI-compatible; preserves async event loop per worker
#   --timeout 120     — RAG requests are slow (embed + vector search + LLM call)
#   --max-requests    — recycle workers after N requests to bound memory growth
#                       from accumulated ChromaDB / ML model state in each worker
#   --access-logfile/-error-logfile "-" — stdout/stderr (12-factor logging)
#
# WEB_CONCURRENCY default is 2. Keep low when running BGE locally because each
# worker loads its own model copy (memory scales linearly with worker count).
# Override at runtime: docker run -e WEB_CONCURRENCY=4 ...
CMD ["sh", "-c", "exec gunicorn main:app \
    -k uvicorn.workers.UvicornWorker \
    --workers $WEB_CONCURRENCY \
    --bind 0.0.0.0:8000 \
    --timeout 120 \
    --graceful-timeout 30 \
    --max-requests 1000 \
    --max-requests-jitter 100 \
    --access-logfile - \
    --error-logfile - \
    --log-level $LOG_LEVEL"]