from typing import Dict, Any, Optional
from pathlib import Path
import os
import sys
import tempfile
from datetime import datetime, timezone
import httpx
from urllib.parse import urlparse
from app.utils.storage.storage import Storage
import subprocess

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
try:
    from app.config.config import DataExtractionConfig as config
    from app.utils.logger_utils import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)

try:
    from docx import Document
except ImportError:
    logger.warning("python-docx not installed. Install with: pip install python-docx")
    Document = None


class DocExtractor:
    """
    Word document (.doc, .docx) file extraction utility for IntelliRAG.
    Extracts text content from paragraphs, tables, headers, footers, and shapes.
    Supports both old .doc (binary) and modern .docx (XML) formats.
    """

    def __init__(self):
        if Document is None:
            logger.warning("Word document extraction requires python-docx library")

    @staticmethod
    def _is_url(path: str) -> bool:
        """Check if the given path is a URL."""
        try:
            result = urlparse(str(path))
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    @staticmethod
    async def _convert_doc_to_docx(doc_path: str) -> str:
        """
        Convert .doc (binary) to .docx (XML) format using LibreOffice.
        Returns path to converted file or raises exception.
        """
        try:
            output_dir = tempfile.gettempdir()
            output_path = os.path.join(output_dir, f"{Path(doc_path).stem}.docx")
            
            # Try using LibreOffice if available
            cmd = [
                "libreoffice",
                "--headless",
                "--convert-to", "docx",
                "--outdir", output_dir,
                doc_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, timeout=30)
            
            if result.returncode == 0 and os.path.exists(output_path):
                logger.info(f"Successfully converted .doc to .docx: {output_path}")
                return output_path
            else:
                raise Exception(f"LibreOffice conversion failed: {result.stderr.decode()}")
        
        except FileNotFoundError:
            logger.warning("LibreOffice not found. Cannot convert .doc files. Please install LibreOffice.")
            raise Exception("LibreOffice not installed. Cannot convert .doc files. Install with: sudo apt-get install libreoffice")
        except Exception as e:
            logger.error(f"Error converting .doc to .docx: {str(e)}")
            raise

    async def _download_file(self, url: str, temp_dir: str = None) -> str:
        suffix = Path(urlparse(url).path).suffix.lower() or '.docx'
        return await Storage.download_to_temp(url, suffix=suffix, temp_dir=temp_dir)

    async def process_file(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """
        Main async entry point for Word document extraction.
        Handles both local files and URLs.
        Automatically converts .doc (binary) to .docx (XML) if needed.

        Args:
            file_path: Local path to the Word document or URL.
            **kwargs: extraction parameters

        Returns:
            Dict containing:
                - text: Concatenated text from all paragraphs and tables
                - metadata: Document stats
                - status: HTTP-like status code (200 for success)
            OR on error:
                - error: Error message
                - status: HTTP-like error code
                - text: Empty string
                - metadata: None
        """
        logger.info(f"Processing Word document: {file_path}")

        temp_file_path = None
        converted_file_path = None
        try:
            # If it's a URL, download to temporary file
            if self._is_url(file_path):
                logger.info(f"Detected URL, downloading from: {file_path}")
                temp_file_path = await self._download_file(file_path)
                logger.info(f"Downloaded to temporary file: {temp_file_path}")
                file_to_process = temp_file_path
            else:
                file_to_process = file_path

            # Check if it's a .doc file (old binary format)
            file_ext = Path(file_to_process).suffix.lower()
            if file_ext == '.doc':
                logger.info(f"Detected .doc format, converting to .docx...")
                try:
                    converted_file_path = await self._convert_doc_to_docx(file_to_process)
                    file_to_process = converted_file_path
                except Exception as e:
                    logger.error(f"Failed to convert .doc file: {str(e)}")
                    return {
                        "error": f"Cannot process .doc files without LibreOffice: {str(e)}",
                        "status": 415,
                        "text": "",
                        "metadata": None
                    }

            result = await self.extract(file_to_process, original_source=file_path, **kwargs)
            return result

        except Exception as e:
            logger.error(f"Error processing Word document {file_path}: {str(e)}", exc_info=True)
            return {
                "error": str(e),
                "status": 500,
                "text": "",
                "metadata": None
            }
        finally:
            # Clean up temporary files
            for temp_path in [temp_file_path, converted_file_path]:
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.unlink(temp_path)
                    except Exception:
                        pass


    async def extract(self, file_path: str, original_source: str = None, **kwargs) -> Dict[str, Any]:
        """
        Core extraction method for Word documents.

        Args:
            file_path: Local path to the Word document.
            original_source: Original URL or path if file_path is temporary.
            **kwargs: extraction parameters

        Returns:
            Dict containing:
                - text: Concatenated text from all content
                - metadata: Document stats
                - status: HTTP-like status code (200 for success)
            OR on error:
                - error: Error message
                - status: HTTP-like error code
                - text: Empty string
                - metadata: None
        """
        if Document is None:
            return {
                "error": "python-docx library not installed. Install with: pip install python-docx",
                "status": 500,
                "text": "",
                "metadata": None
            }

        try:
            file_path_obj = Path(file_path)
            
            if not file_path_obj.exists():
                return {
                    "error": f"File not found: {file_path}",
                    "status": 404,
                    "text": "",
                    "metadata": None
                }

            if not file_path_obj.is_file():
                return {
                    "error": f"Path is not a file: {file_path}",
                    "status": 400,
                    "text": "",
                    "metadata": None
                }

            # Load the Word document
            doc = Document(file_path)
            
            # Extract text from all paragraphs
            text_content = []
            
            # Add paragraph text
            for para in doc.paragraphs:
                if para.text.strip():
                    text_content.append(para.text)
            
            # Extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        text_content.append(" | ".join(row_text))
            
            # Extract text from headers and footers
            for section in doc.sections:
                # Headers
                for paragraph in section.header.paragraphs:
                    if paragraph.text.strip():
                        text_content.append(f"[HEADER] {paragraph.text}")
                
                # Footers
                for paragraph in section.footer.paragraphs:
                    if paragraph.text.strip():
                        text_content.append(f"[FOOTER] {paragraph.text}")
            
            # Combine all text
            full_text = "\n".join(text_content)
            
            # Prepare metadata
            metadata = {
                "source": original_source or file_path,
                "file_format": "docx",
                "extracted_text_length": len(full_text),
                "paragraph_count": len(doc.paragraphs),
                "table_count": len(doc.tables),
                "section_count": len(doc.sections),
                "extraction_timestamp": datetime.now(timezone.utc).isoformat()
            }

            logger.info(f"Successfully extracted {len(full_text)} characters from Word document")
            
            return {
                "text": full_text,
                "metadata": metadata,
                "status": 200
            }

        except Exception as e:
            logger.error(f"Error extracting Word document: {str(e)}", exc_info=True)
            return {
                "error": str(e),
                "status": 500,
                "text": "",
                "metadata": None
            }
