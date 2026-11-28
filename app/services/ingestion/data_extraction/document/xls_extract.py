from typing import Union, Optional, Dict, Any
from pathlib import Path
import os
import tempfile
import pandas as pd
from fastapi import UploadFile, HTTPException
from app.utils.logger_utils import logger
from app.utils.storage.storage import Storage


class ExcelParser:
    """Excel (.xls, .xlsx) parsing utility for IntelliRAG"""

    @staticmethod
    async def _read_excel(
        source,
        sheet_name: Union[str, int, None] = None,
        **kwargs
    ) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """
        Common Excel reading logic.
        Automatically selects engine based on file type.
        If sheet_name is None, reads all sheets.
        """
        if sheet_name is None:
            # Read all sheets
            base_params = {
                "sheet_name": None,
                "engine": None  # let pandas auto-detect (xlrd / openpyxl)
            }
            base_params.update(kwargs)
            return pd.read_excel(source, **base_params)
        else:
            # Read specific sheet
            base_params = {
                "sheet_name": sheet_name,
                "engine": None  # let pandas auto-detect (xlrd / openpyxl)
            }
            base_params.update(kwargs)
            return pd.read_excel(source, **base_params)

    @staticmethod
    async def parse_file(
        file_path: Union[str, Path],
        sheet_name: Union[str, int, None] = None
    ) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """Parse Excel from local file path or URL (S3/HTTP)"""
        logger.info(f"the file path we get {file_path}")
        logger.info(f"the sheet name we get {sheet_name}")
        file_path_str = str(file_path)
        temp_path = None
        try:
            if file_path_str.startswith("http://") or file_path_str.startswith("https://"):
                suffix = Path(file_path_str.split("?")[0]).suffix.lower() or ".xlsx"
                temp_path = await Storage.download_to_temp(file_path_str, suffix=suffix)
                local_path = temp_path
            else:
                local_path = file_path_str
            return await ExcelParser._read_excel(local_path, sheet_name=sheet_name)
        except FileNotFoundError:
            raise FileNotFoundError(f"Excel file not found: {file_path}")
        except ValueError as e:
            raise ValueError(f"Failed to parse Excel file: {str(e)}")
        except pd.errors.EmptyDataError:
            raise ValueError(f"Excel file is empty: {file_path}")
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    @staticmethod
    async def parse_upload(
        file: UploadFile,
        sheet_name: Union[str, int, None] = None
    ) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """Parse Excel uploaded via FastAPI"""
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file uploaded")

        if not file.filename.lower().endswith((".xls", ".xlsx")):
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Only .xls and .xlsx are supported"
            )

        try:
            # UploadFile.file is a SpooledTemporaryFile (stream-safe)
            return await ExcelParser._read_excel(
                file.file,
                sheet_name=sheet_name
            )
        except ValueError as e:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to parse Excel file: {str(e)}"
            )
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Unexpected error while parsing Excel: {str(e)}"
            )
