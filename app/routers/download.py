import io
import os
import zipfile
from enum import Enum
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from config.config import DBConfig
from routers.auth import get_current_user

router = APIRouter(tags=["Download"])


# ---------------------------------------------------------------------------
# Enums / Models
# ---------------------------------------------------------------------------

class DBType(str, Enum):
    relational = "relational"
    vector = "vector"
    all = "all"


class RelationalDBType(str, Enum):
    sqlite = "sqlite"
    psql = "psql"


class DownloadDBRequest(BaseModel):
    type: DBType
    db: Optional[RelationalDBType] = RelationalDBType.sqlite


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_paths():
    sqlite_path = DBConfig.SQLite.DB_PATH
    chroma_path = DBConfig.Chroma.STORAGE_PATH
    return sqlite_path, chroma_path


def _zip_directory(zf: zipfile.ZipFile, directory: str, arcname_prefix: str):
    """Recursively add a directory into an open ZipFile."""
    root = Path(directory)
    for file_path in root.rglob("*"):
        if file_path.is_file():
            zf.write(file_path, os.path.join(arcname_prefix, file_path.relative_to(root)))


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@router.post("/download/db", dependencies=[Depends(get_current_user)])
async def download_db(request: DownloadDBRequest):
    sqlite_path, chroma_path = _resolve_paths()

    # Validate paths required for the requested type
    if request.type in (DBType.relational, DBType.all):
        if not sqlite_path or not Path(sqlite_path).exists():
            raise HTTPException(status_code=404, detail="SQLite database file not found")

    if request.type in (DBType.vector, DBType.all):
        if not chroma_path or not Path(chroma_path).exists():
            raise HTTPException(status_code=404, detail="ChromaDB directory not found")

    # --- relational only: return raw SQLite binary file ---
    if request.type == DBType.relational:
        if request.db == RelationalDBType.sqlite:
            return FileResponse(
                path=sqlite_path,
                media_type="application/octet-stream",
                filename=Path(sqlite_path).name,
            )
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported relational db: '{request.db}'. Only 'sqlite' is supported.",
        )

    # --- vector only: zip ChromaDB directory ---
    if request.type == DBType.vector:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            _zip_directory(zf, chroma_path, "vector")
        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=vector_db.zip"},
        )

    # --- all: zip raw SQLite file + ChromaDB together ---
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sqlite_path, os.path.join("relational", Path(sqlite_path).name))
        _zip_directory(zf, chroma_path, "vector")
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=all_db.zip"},
    )
