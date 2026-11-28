from typing import Dict, Any, Optional
from pathlib import Path
import os
import sys
import tempfile
from datetime import datetime, timezone
import httpx
from urllib.parse import urlparse
from app.utils.storage.storage import Storage

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
try:
    from app.config.config import DataExtractionConfig as config
    from app.utils.logger_utils import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)


class TxtExtractor:
    """
    Text file (.txt) extraction utility for IntelliRAG.
    Handles local and remote .txt files with encoding detection and fallback chains.
    """

    def __init__(self):
        self.encodings = getattr(config, 'encoding_chain', ['utf-8', 'latin-1', 'cp1252'])

    @staticmethod
    def _is_url(path: str) -> bool:
        """Check if the given path is a URL."""
        try:
            result = urlparse(str(path))
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    async def _download_file(self, url: str, temp_dir: str = None) -> str:
        return await Storage.download_to_temp(url, suffix='.txt', temp_dir=temp_dir)

    async def process_file(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """
        Main async entry point for text file extraction.
        Handles both local files and URLs.

        Args:
            file_path: Local path to the text file or URL.
            **kwargs: extraction parameters

        Returns:
            Dict containing:
                - text: Extracted text content
                - metadata: File stats
                - status: HTTP-like status code (200 for success)
            OR on error:
                - error: Error message
                - status: HTTP-like error code
                - text: Empty string
                - metadata: None
        """
        logger.info(f"Processing text file: {file_path}")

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
            logger.error(f"Error processing text file {file_path}: {str(e)}", exc_info=True)
            return {
                "error": str(e),
                "status": 500,
                "text": "",
                "metadata": None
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
        Core extraction method for text files.
        Tries multiple encodings with fallback chain.

        Args:
            file_path: Local path to the text file.
            original_source: Original URL or path if file_path is temporary.
            **kwargs: extraction parameters

        Returns:
            Dict containing:
                - text: Extracted text content
                - metadata: File stats
                - status: HTTP-like status code (200 for success)
            OR on error:
                - error: Error message
                - status: HTTP-like error code
                - text: Empty string
                - metadata: None
        """
        logger.info(f"Starting text file extraction from: {file_path}")
        try:
            content = None
            used_encoding = None

            # Try encodings in order
            for encoding in self.encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        content = f.read()
                    used_encoding = encoding
                    logger.info(f"Successfully read file with encoding: {encoding}")
                    break
                except (UnicodeDecodeError, LookupError) as e:
                    logger.error(f"Failed to decode with {encoding}: {str(e)}")
                    continue

            if content is None:
                return {
                    "error": f"Failed to decode file with any of these encodings: {', '.join(self.encodings)}",
                    "status": 400,
                    "text": "",
                    "metadata": None
                }

            # Get file stats
            file_size = os.path.getsize(file_path)
            word_count = len(content.split())
            line_count = len(content.splitlines())

            # Prepare metadata
            metadata = {
                "source": original_source or file_path,
                "file_size_bytes": file_size,
                "character_count": len(content),
                "word_count": word_count,
                "line_count": line_count,
                "encoding_used": used_encoding,
                "processed_at": datetime.now(timezone.utc).isoformat()
            }

            logger.info(
                f"Text file extraction completed: {file_size} bytes, "
                f"{len(content)} chars, {word_count} words, {line_count} lines"
            )

            return {
                "text": content,
                "metadata": metadata,
                "status": 200
            }

        except FileNotFoundError as e:
            logger.error(f"Text file not found: {file_path}")
            return {
                "error": str(e),
                "status": 404,
                "text": "",
                "metadata": None
            }
        except Exception as e:
            logger.error(f"Unexpected error during text file extraction: {str(e)}", exc_info=True)
            return {
                "error": f"Text extraction failed: {str(e)}",
                "status": 500,
                "text": "",
                "metadata": None
            }
