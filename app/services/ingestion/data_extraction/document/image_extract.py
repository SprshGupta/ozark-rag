"""
ImageExtractor: Extract text from image files via OCR and Vision AI description.
Handles JPG, JPEG, PNG, GIF, BMP, TIF, TIFF, and SVG formats.

Supports:
- Local image files
- Remote image URLs
- OCR text extraction via pytesseract
- Vision AI description via OpenAI GPT-4o-mini
- Combines both outputs for comprehensive text extraction
"""

from typing import Dict, Any
from pathlib import Path
import os
import sys
import asyncio
import base64
import tempfile
from datetime import datetime, timezone
import httpx
from urllib.parse import urlparse
from app.utils.storage.storage import Storage

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
try:
    from app.config.config import DataExtractionConfig as config
    from app.utils.base_utils import resolve_api_key
    from app.utils.logger_utils import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)
    resolve_api_key = None

# Register AVIF codec for Pillow if the plugin is installed
try:
    import pillow_avif  # noqa: F401
except ImportError:
    pass


class ImageExtractor:
    """
    Image file (.png, .jpg, .gif, .bmp, .tif, .svg) extraction utility for IntelliRAG.
    Extracts text using OCR (pytesseract) and generates descriptions using OpenAI Vision API.
    """

    SUPPORTED_FORMATS = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tif', '.tiff', '.svg', '.webp']

    def __init__(self, api_key: str = None):
        self.ocr_available = False
        self.vision_available = False
        self._Image = None
        self._fallback_api_key = api_key or (config.OPENAI_API_KEY if hasattr(config, 'OPENAI_API_KEY') else None)

        # Initialize Pillow (used by both OCR and Vision AI for image normalization)
        try:
            from PIL import Image
            self._Image = Image
            logger.info("ImageExtractor: Pillow initialized")
        except ImportError:
            logger.warning("Pillow not installed. Image processing will be limited.")

        # Initialize OCR (pytesseract)
        if self._Image is not None:
            try:
                import pytesseract
                self._pytesseract = pytesseract
                self.ocr_available = True
                logger.info("ImageExtractor: OCR (pytesseract) initialized")
            except ImportError:
                logger.warning("pytesseract not installed. OCR will be unavailable. "
                               "Install with: pip install pytesseract")

        # Vision AI client is created at call time via _make_vision_client()
        try:
            from openai import OpenAI  # noqa: F401 — verify the library is installed
            self.vision_available = True
            logger.info("ImageExtractor: Vision AI (GPT-4o-mini) available")
        except ImportError:
            logger.warning("openai not installed. Vision description will be unavailable.")

        if not self.ocr_available and not self.vision_available:
            logger.error("ImageExtractor: Neither OCR nor Vision AI available. "
                         "Image extraction will not produce meaningful results.")

    def _make_vision_client(self, tenant_id: str = None):
        from openai import OpenAI
        api_key = (
            (resolve_api_key("openai", tenant_id=tenant_id) if resolve_api_key else None)
            or self._fallback_api_key
        )
        if not api_key:
            return None
        return OpenAI(api_key=api_key)

    @staticmethod
    def _is_url(path: str) -> bool:
        try:
            result = urlparse(str(path))
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    @staticmethod
    def _get_image_format(file_path: str) -> str:
        return Path(file_path).suffix.lower().lstrip('.')

    @staticmethod
    def _detect_format_from_magic(file_path: str) -> str:
        """Detect actual image format from magic bytes, ignoring file extension."""
        try:
            with open(file_path, 'rb') as f:
                header = f.read(16)
            if header[4:8] in (b'ftyp', ) and b'avif' in header[4:12]:
                return 'avif'
            if header[:4] == b'RIFF' and header[8:12] == b'WEBP':
                return 'webp'
            if header[:3] == b'\xff\xd8\xff':
                return 'jpeg'
            if header[:8] == b'\x89PNG\r\n\x1a\n':
                return 'png'
            if header[:6] in (b'GIF87a', b'GIF89a'):
                return 'gif'
            if header[:2] == b'BM':
                return 'bmp'
        except Exception:
            pass
        return 'unknown'

    async def _download_file(self, url: str) -> str:
        suffix = Path(urlparse(url).path).suffix.lower() or '.png'
        return await Storage.download_to_temp(url, suffix=suffix, timeout=60.0)

    def _extract_ocr_text(self, file_path: str) -> str:
        if not self.ocr_available:
            return ""

        try:
            image = self._Image.open(file_path)

            # Convert to RGB if necessary (handles RGBA, P mode, etc.)
            if image.mode not in ('L', 'RGB'):
                image = image.convert('RGB')

            text = self._pytesseract.image_to_string(image)
            text = text.strip()
            logger.info(f"OCR extracted {len(text)} characters from image")
            return text
        except Exception as e:
            actual = self._detect_format_from_magic(file_path)
            if actual == 'avif':
                logger.warning(f"OCR skipped: file is AVIF format (extension may be wrong). "
                               f"Install libavif and reinstall Pillow for AVIF support.")
            else:
                logger.warning(f"OCR extraction failed: {str(e)}")
            return ""

    def _extract_svg_text(self, file_path: str) -> str:
        """
        Parse an SVG file as XML and extract all human-readable text.
        Covers <title>, <desc>, <text>, <tspan>, and <metadata> elements.
        Falls back to reading the raw file for plain-text SVGs.
        """
        try:
            import xml.etree.ElementTree as ET
            tree = ET.parse(file_path)
            root = tree.getroot()

            TEXT_TAGS = {'title', 'desc', 'text', 'tspan', 'metadata', 'description'}
            texts = []

            def _walk(elem):
                local = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
                if local in TEXT_TAGS:
                    if elem.text and elem.text.strip():
                        texts.append(elem.text.strip())
                else:
                    # Still recurse into non-text elements looking for nested text/title/desc
                    for child in elem:
                        _walk(child)
                    return
                # Recurse into text containers to capture <tspan> children
                for child in elem:
                    _walk(child)
                if elem.tail and elem.tail.strip():
                    texts.append(elem.tail.strip())

            _walk(root)

            result = '\n'.join(texts)
            logger.info(f"SVG XML text extraction: {len(result)} chars from {len(texts)} text nodes")
            return result
        except Exception as e:
            logger.warning(f"SVG XML text extraction failed: {type(e).__name__}: {str(e)}")
            return ""

    def _get_vision_description(self, file_path: str, tenant_id: str = None) -> str:
        if not self.vision_available:
            return ""

        try:
            import io
            # Normalize to JPEG via Pillow: handles CMYK/progressive JPEGs, resizes large
            # photos to stay within the OpenAI 20 MB image limit, and produces a
            # consistent format the API reliably accepts.
            MAX_SIDE = 1536  # OpenAI high-detail recommendation
            if self._Image is not None:
                image = self._Image.open(file_path)
                # Flatten transparency / unusual modes to RGB
                if image.mode not in ('RGB',):
                    image = image.convert('RGB')
                # Resize if either dimension exceeds MAX_SIDE
                w, h = image.size
                if w > MAX_SIDE or h > MAX_SIDE:
                    scale = MAX_SIDE / max(w, h)
                    image = image.resize((int(w * scale), int(h * scale)), self._Image.LANCZOS)
                    logger.info(f"Resized image from {w}x{h} to {image.size[0]}x{image.size[1]} for Vision AI")
                buf = io.BytesIO()
                image.save(buf, format='JPEG', quality=85)
                image_bytes = buf.getvalue()
                mime_type = 'image/jpeg'
                logger.info(f"Prepared for Vision AI ({self._get_image_format(file_path)} → JPEG, {len(image_bytes)} bytes)")
            else:
                # Pillow unavailable — read raw bytes and guess MIME type
                with open(file_path, 'rb') as f:
                    image_bytes = f.read()
                ext = self._get_image_format(file_path)
                mime_map = {'jpg': 'image/jpeg', 'jpeg': 'image/jpeg',
                            'png': 'image/png', 'gif': 'image/gif', 'webp': 'image/webp'}
                mime_type = mime_map.get(ext, 'image/jpeg')

            b64_image = base64.b64encode(image_bytes).decode('utf-8')

            prompt = (
                "Describe this image in detail for search and retrieval purposes.\n\n"
                "1. CONTENT: What does the image show? (objects, people, animals, scenes, "
                "diagrams, charts, screenshots, artwork, documents, etc.)\n"
                "2. TEXT: Transcribe any text visible in the image exactly as written.\n"
                "3. COLORS AND LAYOUT: Key colors, spatial arrangement, and visual structure.\n"
                "4. PURPOSE: What does this image appear to be? "
                "(e.g., photo, diagram, chart, document scan, screenshot, illustration)\n\n"
                "Be thorough — your description will be used to answer questions about this image."
            )

            vision_client = self._make_vision_client(tenant_id)
            if not vision_client:
                logger.warning("OpenAI API key not configured. Vision description will be unavailable.")
                return ""
            response = vision_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_image}"}},
                    ],
                }],
            )
            description = response.choices[0].message.content or ""
            logger.info(f"Vision AI generated {len(description)} character description")
            return description
        except Exception as e:
            actual = self._detect_format_from_magic(file_path)
            if actual == 'avif':
                logger.error(f"Vision AI skipped: file is AVIF format (extension may be wrong). "
                             f"Install libavif and reinstall Pillow for AVIF support.")
            else:
                logger.error(f"Vision AI description failed: {type(e).__name__}: {str(e)}", exc_info=True)
            return ""

    async def process_file(self, file_path: str, tenant_id: str = None, **kwargs) -> Dict[str, Any]:
        """
        Main async entry point for image file extraction.
        Handles both local files and URLs.

        Returns:
            Dict with text (combined OCR + vision), metadata, and status.
        """
        logger.info(f"Processing image file: {file_path}")

        temp_file_path = None
        try:
            # Download if URL
            if self._is_url(file_path):
                logger.info(f"Detected URL, downloading from: {file_path}")
                temp_file_path = await self._download_file(file_path)
                file_to_process = temp_file_path
            else:
                file_to_process = file_path

            # Verify file exists
            if not os.path.exists(file_to_process):
                return {
                    "error": f"File not found: {file_to_process}",
                    "status": 404,
                    "text": "",
                    "metadata": None
                }

            # Verify format
            image_format = self._get_image_format(file_to_process)
            if f".{image_format}" not in self.SUPPORTED_FORMATS:
                return {
                    "error": f"Unsupported image format: {image_format}. Supported: {', '.join(self.SUPPORTED_FORMATS)}",
                    "status": 400,
                    "text": "",
                    "metadata": None
                }

            # For SVG: parse XML to extract embedded text elements first
            svg_text = ""
            if image_format == 'svg':
                svg_text = await asyncio.to_thread(self._extract_svg_text, file_to_process)

            # Extract OCR text and vision description in parallel
            ocr_text, vision_description = await asyncio.gather(
                asyncio.to_thread(self._extract_ocr_text, file_to_process),
                asyncio.to_thread(self._get_vision_description, file_to_process, tenant_id),
            )

            # Combine outputs — SVG text first (most reliable for SVG files)
            text_parts = []
            if svg_text:
                text_parts.append(f"SVG Text Content:\n{svg_text}")
            if ocr_text:
                text_parts.append(f"OCR Text:\n{ocr_text}")
            if vision_description:
                text_parts.append(f"Image Description:\n{vision_description}")

            combined_text = "\n\n".join(text_parts)

            if not combined_text:
                combined_text = "No text or description could be extracted from this image."

            # Log the extracted content
            logger.info(f"Image extraction completed: SVG={len(svg_text)} chars, OCR={len(ocr_text)} chars, Vision={len(vision_description)} chars, Total={len(combined_text)} chars")

            # Build metadata
            file_size = os.path.getsize(file_to_process)
            metadata = {
                'source': file_path,
                'file_format': image_format,
                'file_size_bytes': file_size,
                'ocr_text_length': len(ocr_text),
                'vision_description_length': len(vision_description),
                'combined_text_length': len(combined_text),
                'ocr_available': self.ocr_available,
                'vision_available': self.vision_available,
                'extraction_timestamp': datetime.now(timezone.utc).isoformat()
            }

            return {
                "text": combined_text,
                "metadata": metadata,
                "status": 200
            }

        except Exception as e:
            logger.error(f"Image extraction failed: {str(e)}", exc_info=True)
            return {
                "error": str(e),
                "status": 500,
                "text": "",
                "metadata": None
            }
        finally:
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                    logger.info(f"Cleaned up temporary file: {temp_file_path}")
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary file {temp_file_path}: {str(e)}")