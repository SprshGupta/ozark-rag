from typing import Dict, List, Union, Any, Optional
from pathlib import Path
import pandas as pd
import os
import sys
from datetime import datetime, timezone
import httpx
import tempfile
from urllib.parse import urlparse
from app.utils.storage.storage import Storage

# Adjust these imports based on your actual project structure
# If specific config/logger aren't available, standard print/logging can be used
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
try:
    from app.config.config import DataExtractionConfig as config
    from app.utils.logger_utils import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)
    config = type('Config', (), {'CSV_FORMAT_STYLE': 'row_based', 'CSV_MAX_ROWS': 100})()


class CsvExtractor:
    """
    CSV parsing utility for IntelliRAG.
    Handles local CSV files with robust encoding fallback and multiple output formats.
    """

    def __init__(self):
        # Default settings if not overridden in methods
        self.default_format = getattr(config, 'CSV_FORMAT_STYLE', 'row_based')
        self.max_rows = getattr(config, 'CSV_MAX_ROWS', 100)

    @staticmethod
    def _read_csv_with_fallback(source: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Common CSV reading logic with encoding fallback (UTF-8 -> Latin1)."""
        base_params = {
            'sep': None,  # Auto-detect separator
            'engine': 'python',  # More robust parsing
        }
        # low_memory is not supported with engine='python'
        if kwargs.get('engine', 'python') != 'python':
            base_params['low_memory'] = False

        # Handle pandas version compatibility for bad lines parameter
        try:
            base_params['on_bad_lines'] = 'skip'  # pandas >= 1.3
        except TypeError:
            base_params['error_bad_lines'] = False  # pandas < 1.3

        base_params.update(kwargs)

        try:
            logger.info(f"Attempting to read CSV with UTF-8 encoding from {source}")
            return pd.read_csv(source, encoding='utf-8', **base_params)
        except UnicodeDecodeError:
            logger.warning(f"UTF-8 decoding failed for {source}, falling back to latin1")
            return pd.read_csv(source, encoding='latin1', **base_params)

    @staticmethod
    def parse_file(file_path: Union[str, Path]) -> pd.DataFrame:
        """Parse CSV from local file path."""
        try:
            logger.info(f"Parsing CSV file: {file_path}")
            return CsvExtractor._read_csv_with_fallback(file_path)
        except FileNotFoundError:
            logger.error(f"CSV file not found: {file_path}")
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        except pd.errors.EmptyDataError:
            logger.error(f"CSV file is empty: {file_path}")
            raise ValueError(f"CSV file is empty: {file_path}")

    def _is_url(self, path: str) -> bool:
        """Check if the given path is a URL."""
        try:
            result = urlparse(str(path))
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    async def _download_file(self, url: str, temp_dir: str = None) -> str:
        return await Storage.download_to_temp(url, suffix='.csv', temp_dir=temp_dir)

    async def process_file(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """
        Alias for extract() method to maintain compatibility.
        This method is called by DataExtractor.extract_csv()

        Args:
            file_path: Local path to the CSV file or URL.
            **kwargs: extraction parameters (format_style, max_rows, delimiter, etc.)

        Returns:
            Dict containing:
                - text: Formatted string representation of CSV data
                - metadata: Dictionary of file stats
                - raw_data: The actual DataFrame object
                - status: HTTP-like status code (200 for success)
            OR on error:
                - error: Error message
                - status: HTTP-like error code
                - text: Empty string
                - metadata: None
                - raw_data: None
        """
        logger.info(f"Processing CSV file: {file_path}")

        temp_file_path = None
        try:
            # If it's a URL, download to temporary file
            if self._is_url(file_path):
                logger.info(f"Detected URL, downloading from: {file_path}")
                temp_file_path = await self._download_file(file_path)
                logger.info(f"Downloaded to temporary file: {temp_file_path}")
                file_to_process = temp_file_path
            else:
                file_to_process = file_path

            result = await self.extract(file_to_process, original_source=file_path, **kwargs)
            return result

        except Exception as e:
            logger.error(f"Error processing CSV file {file_path}: {str(e)}", exc_info=True)
            return {
                "error": str(e),
                "status": 500,
                "text": "",
                "metadata": None,
                "raw_data": None
            }
        finally:
            # Clean up temporary file
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                except Exception:
                    pass

    async def extract(self, file_path: str, original_source: str = None, **kwargs) -> Dict[str, Any]:
        """
        High-level extraction method called by DataExtractor facade.

        Args:
            file_path: Local path to the CSV file.
            original_source: Original URL or path if file_path is temporary.
            **kwargs: extraction parameters (format_style, max_rows, delimiter, etc.)

        Returns:
            Dict containing:
                - text: Formatted string representation of CSV data
                - metadata: Dictionary of file stats
                - raw_data: The actual DataFrame object
                - status: HTTP-like status code (200 for success)
            OR on error:
                - error: Error message
                - status: HTTP-like error code
                - text: Empty string
                - metadata: None
                - raw_data: None
        """
        logger.info(f"Starting CSV extraction from: {file_path}")
        try:
            # 1. Parse the local file
            df = self.parse_file(file_path)

            # 2. Convert DataFrame to text representation
            # We pass kwargs so users can override format_style per call
            text_output = self._dataframe_to_text(df, **kwargs)

            # 3. Prepare metadata
            metadata = {
                "source": original_source or file_path,
                "rows": len(df),
                "columns": list(df.columns),
                "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
                "shape": df.shape,
                "processed_at": datetime.now(timezone.utc).isoformat()
            }

            logger.info(f"CSV extraction completed: {len(df)} rows, {len(df.columns)} columns")

            return {
                "text": text_output,
                "metadata": metadata,
                "raw_data": df,
                "status": 200
            }

        except FileNotFoundError as e:
            logger.error(f"CSV file not found: {file_path}")
            return {
                "error": str(e),
                "status": 404,
                "text": "",
                "metadata": None,
                "raw_data": None
            }
        except ValueError as e:
            logger.error(f"CSV parsing error: {str(e)}")
            return {
                "error": str(e),
                "status": 400,
                "text": "",
                "metadata": None,
                "raw_data": None
            }
        except Exception as e:
            logger.error(f"Unexpected error during CSV extraction: {str(e)}", exc_info=True)
            return {
                "error": f"CSV extraction failed: {str(e)}",
                "status": 500,
                "text": "",
                "metadata": None,
                "raw_data": None
            }

    def _dataframe_to_text(self, df: pd.DataFrame, format_style: Optional[str] = None, **kwargs) -> str:
        """
        Convert DataFrame to text representation.

        Styles:
            - "row_based" (default): "Row 1: ColA: val | ColB: val..."
            - "columnar": "Column 'Age': 5 values. Samples: 20, 30..."
            - "summary": Statistical summary of the data.
            - "markdown": Standard Markdown table.

        Args:
            df: DataFrame to convert
            format_style: Output format style
            **kwargs: Additional parameters (e.g., max_rows for markdown)

        Returns:
            Formatted string representation of the DataFrame
        """
        # Use provided format or fallback to default
        style = format_style or self.default_format

        if style == "row_based":
            text_rows = []
            for position, (idx, row) in enumerate(df.iterrows(), start=1):
                # Filter out NaNs to keep text clean
                row_parts = [f"{col}: {val}" for col, val in row.items() if pd.notna(val)]
                if row_parts:  # Only add non-empty rows
                    row_text = " | ".join(row_parts)
                    text_rows.append(f"Row {position}: {row_text}")
            return "\n\n".join(text_rows)

        elif style == "columnar":
            text_parts = []
            for col in df.columns:
                col_data = df[col].dropna()
                if len(col_data) > 0:
                    sample_values = col_data.head(5).tolist()
                    text_parts.append(
                        f"Column '{col}': {len(col_data)} non-null values. "
                        f"Sample values: {', '.join(map(str, sample_values))}"
                    )
                else:
                    text_parts.append(f"Column '{col}': 0 non-null values.")
            return "\n\n".join(text_parts)

        elif style == "summary":
            summary = [
                "CSV Data Summary:",
                f"Dimensions: {len(df)} rows x {len(df.columns)} columns",
                f"Columns: {', '.join(df.columns)}",
                "\nNumeric Statistics:"
            ]

            # Add stats for numeric columns if they exist
            numeric_cols = df.select_dtypes(include=['number']).columns
            if len(numeric_cols) > 0:
                summary.append(df[numeric_cols].describe().to_string())
            else:
                summary.append("No numeric columns found.")

            return "\n".join(summary)

        elif style == "markdown":
            max_rows = kwargs.get("max_rows", self.max_rows)
            df_subset = df.head(max_rows)
            try:
                md_text = df_subset.to_markdown(index=False)
            except ImportError:
                # Fallback if tabulate not installed (required for to_markdown)
                logger.warning("tabulate not installed, falling back to string representation")
                md_text = df_subset.to_string(index=False)

            if len(df) > max_rows:
                md_text += f"\n\n... ({len(df) - max_rows} more rows not shown)"
            return md_text

        else:
            # Fallback to row_based
            logger.warning(f"Unknown format style '{style}', using row_based format")
            return self._dataframe_to_text(df, format_style="row_based", **kwargs)