from typing import Dict, Any, Optional, Union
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

try:
    from pptx import Presentation
except ImportError:
    logger.warning("python-pptx not installed. Install with: pip install python-pptx")
    Presentation = None


class PowerPointExtractor:
    """
    PowerPoint (.ppt, .pptx) file extraction utility for IntelliRAG.
    Extracts text content from slides, notes, and speaker notes.
    """

    def __init__(self):
        if Presentation is None:
            logger.warning("PowerPoint extraction requires python-pptx library")

    @staticmethod
    def _is_url(path: str) -> bool:
        """Check if the given path is a URL."""
        try:
            result = urlparse(str(path))
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    async def _download_file(self, url: str, temp_dir: str = None) -> str:
        return await Storage.download_to_temp(url, suffix='.pptx', temp_dir=temp_dir)

    async def process_file(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """
        Main async entry point for PowerPoint extraction.
        Handles both local files and URLs.

        Args:
            file_path: Local path to the PowerPoint file or URL.
            **kwargs: extraction parameters

        Returns:
            Dict containing:
                - text: Concatenated text from all slides
                - metadata: Presentation stats
                - status: HTTP-like status code (200 for success)
            OR on error:
                - error: Error message
                - status: HTTP-like error code
                - text: Empty string
                - metadata: None
        """
        logger.info(f"Processing PowerPoint file: {file_path}")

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
            logger.error(f"Error processing PowerPoint file {file_path}: {str(e)}", exc_info=True)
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
        Core extraction method for PowerPoint files.

        Args:
            file_path: Local path to the PowerPoint file.
            original_source: Original URL or path if file_path is temporary.
            **kwargs: extraction parameters

        Returns:
            Dict containing:
                - text: Concatenated text from all slides
                - metadata: Presentation stats
                - status: HTTP-like status code (200 for success)
            OR on error:
                - error: Error message
                - status: HTTP-like error code
                - text: Empty string
                - metadata: None
        """
        if Presentation is None:
            return {
                "error": "python-pptx library not installed. Install with: pip install python-pptx",
                "status": 500,
                "text": "",
                "metadata": None
            }

        logger.info(f"Starting PowerPoint extraction from: {file_path}")
        try:
            # 1. Load presentation
            prs = Presentation(file_path)
            
            if not prs.slides:
                return {
                    "text": "",
                    "metadata": {"slide_count": 0, "character_count": 0, "word_count": 0, "has_speaker_notes": False, "processed_at": datetime.now(timezone.utc).isoformat()},
                    "status": 200
                }

            # 2. Extract text from all slides
            slide_texts = []
            for slide_num, slide in enumerate(prs.slides, 1):
                slide_content = self._extract_slide_content(slide, slide_num)
                slide_texts.append(slide_content)

            # 3. Combine all text
            full_text = "\n\n".join(slide_texts)

            # 4. Prepare metadata
            metadata = {
                "source": original_source or file_path,
                "slide_count": len(prs.slides),
                "character_count": len(full_text),
                "word_count": len(full_text.split()),
                "has_speaker_notes": any(
                    (slide.has_notes_slide and 
                     len(slide.notes_slide.notes_text_frame.text.strip()) > 0)
                    for slide in prs.slides
                ),
                "processed_at": datetime.now(timezone.utc).isoformat()
            }

            logger.info(
                f"PowerPoint extraction completed: {len(prs.slides)} slides, "
                f"{len(full_text)} chars, {metadata['word_count']} words"
            )

            return {
                "text": full_text,
                "metadata": metadata,
                "status": 200
            }

        except FileNotFoundError as e:
            logger.error(f"PowerPoint file not found: {file_path}")
            return {
                "error": str(e),
                "status": 404,
                "text": "",
                "metadata": None
            }
        except Exception as e:
            logger.error(f"Unexpected error during PowerPoint extraction: {str(e)}", exc_info=True)
            return {
                "error": f"PowerPoint extraction failed: {str(e)}",
                "status": 500,
                "text": "",
                "metadata": None
            }

    @staticmethod
    def _extract_slide_content(slide, slide_num: int) -> str:
        """
        Extract text content from a single slide.
        
        Extracts:
        - Text from all shapes (titles, text boxes, etc.)
        - Speaker notes
        """
        content_parts = [f"--- Slide {slide_num} ---"]
        has_content = False

        # Extract text from shapes
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                content_parts.append(shape.text)
                has_content = True

        # Extract speaker notes
        if slide.has_notes_slide:
            notes_text = slide.notes_slide.notes_text_frame.text.strip()
            if notes_text:
                content_parts.append(f"[Notes: {notes_text}]")
                has_content = True
        
        # If no content found, add placeholder to indicate we processed the slide
        if not has_content:
            content_parts.append("[Image or empty slide]")

        return "\n".join(content_parts)
