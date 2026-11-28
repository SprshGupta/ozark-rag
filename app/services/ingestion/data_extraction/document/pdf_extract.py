"""
PdfExtractor: implement PDF extraction logic here.
Keep heavy deps local to this file so other modules don't need them.
"""
from typing import Dict, List, Optional
from pathlib import Path
import PyPDF2
import pdfplumber
import pandas as pd
import os, sys
import fitz  # PyMuPDF
import base64
import cv2
import numpy as np
import tempfile
import httpx
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.config.config import DataExtractionConfig as config, StorageConfig, UniStackConfig, VisionLLMConfig
from app.utils.base_utils import resolve_api_key
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from app.utils.logger_utils import logger
from app.utils.storage.storage import Storage
from landingai_ade import LandingAIADE
from landingai_ade.types import ParseResponse
from datetime import timezone, datetime

class DocumentContent:
    """Class to represent different types of content in a document."""
    def __init__(self, content: str, content_type: str, page_num: int, metadata: Dict = None):
        self.content = content
        self.content_type = content_type  # 'text', 'table', 'image_caption'
        self.page_num = page_num
        self.metadata = metadata or {}


class PdfExtractor:
    """Enhanced document processor with smart chunking and content type handling."""
    def __init__(self, process_images=None, image_min_size=None, llm_provider=None, api_key: Optional[str] = None):
        self.llm_provider = llm_provider or config.VISION_LLM_PROVIDER
        if self.llm_provider not in ("openai", "unistack"):
            raise ValueError(
                f"Unsupported llm_provider: '{self.llm_provider}'. "
                "Supported: 'openai', 'unistack'."
            )

        self.process_images = process_images if process_images is not None else config.PROCESS_IMAGES
        self.image_min_size = image_min_size if image_min_size is not None else config.IMAGE_MIN_SIZE
        self.processed_image_hashes = set()  # Track processed images to avoid duplicates

        logger.info(f"DocumentProcessor initialized: process_images={self.process_images}, image_min_size={self.image_min_size}, llm_provider={self.llm_provider}")

    def _make_vision_llm(self, tenant_id: Optional[str] = None) -> ChatOpenAI:
        api_key = resolve_api_key(self.llm_provider, tenant_id=tenant_id)
        if self.llm_provider == "unistack":
            return ChatOpenAI(
                model=VisionLLMConfig.UniStack.MODEL,
                api_key=api_key or UniStackConfig.PROXY_API_KEY,
                base_url=UniStackConfig.PROXY_BASE_URL,
            )
        else:
            return ChatOpenAI(
                model=VisionLLMConfig.OpenAI.MODEL,
                api_key=api_key or config.OPENAI_API_KEY,
            )

    def _extract_tables(self, pdf_path: Path) -> List[Dict]:
        """Extract tables from PDF with enhanced metadata."""
        tables_data = []
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                tables = page.extract_tables()
                for table_num, table in enumerate(tables, 1):
                    if table and any(any(cell for cell in row) for row in table):
                        df = pd.DataFrame(table[1:], columns=table[0])
                        tables_data.append({
                            'table': df,
                            'page_num': page_num,
                            'table_num': table_num,
                            'row_count': len(df),
                            'col_count': len(df.columns)
                        })
        return tables_data

    def _extract_text_pypdf2(self, pdf_reader: PyPDF2.PdfReader) -> List[DocumentContent]:
        """Extract text content by page using PyPDF2."""
        contents = []
        for page_num, page in enumerate(pdf_reader.pages, 1):
            text = page.extract_text() or ""
            if text.strip():
                contents.append(DocumentContent(
                    content=text,
                    content_type='text',
                    page_num=page_num,
                    metadata={'type': 'main_text'}
                ))
        return contents

    def _extract_text_pdfplumber(self, pdf_path: Path) -> List[DocumentContent]:
        """Extract text content by page using pdfplumber."""
        contents = []
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                if text.strip():
                    contents.append(DocumentContent(
                        content=text,
                        content_type='text',
                        page_num=page_num,
                        metadata={'type': 'main_text'}
                    ))
        return contents

    def _get_image_description(self, image_bytes: bytes, context: str, tenant_id: Optional[str] = None) -> str:
        """Generate a description for an image using a vision model."""
        b64_image = base64.b64encode(image_bytes).decode('utf-8')
        prompt = f"""Describe the image in detail. This image was found on a document page with the following nearby text. Use this text to inform your description, focusing on what the image illustrates in the context of the document.

Context: "{context}"""

        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"},
                },
            ]
        )

        try:
            vision_llm = self._make_vision_llm(tenant_id)
            response = vision_llm.invoke([message])
            return response.content
        except Exception as e:
            logger.error(f"Error generating image description: {e}")
            return "Description could not be generated for this image."

    def _process_single_image(self, image_data: Dict, index: int, total: int, tenant_id: Optional[str] = None) -> Dict:
        """Process a single image and return the result with metadata."""
        try:
            logger.info(f"Processing image {index + 1}/{total} from page {image_data['page_num']}")
            description = self._get_image_description(
                image_data['image_bytes'],
                image_data['context'],
                tenant_id=tenant_id,
            )
            return {
                'success': True,
                'description': description,
                'page_num': image_data['page_num'],
                'image_index': image_data['image_index_on_page']
            }
        except Exception as e:
            logger.error(f"Error processing image {index + 1}/{total}: {str(e)}")
            return {
                'success': False,
                'description': "Description could not be generated for this image.",
                'page_num': image_data['page_num'],
                'image_index': image_data['image_index_on_page'],
                'error': str(e)
            }
    
    def _process_images_parallel(self, images_data: List[Dict], max_workers: int = None, tenant_id: Optional[str] = None) -> List[Dict]:
        """Process multiple images in parallel using ThreadPoolExecutor."""
        if not images_data:
            return []

        max_workers = max_workers or min(config.MAX_PARALLEL_WORKERS, len(images_data))
        logger.info(f"Processing {len(images_data)} images in parallel with {max_workers} workers")

        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_image = {
                executor.submit(
                    self._process_single_image,
                    img_data,
                    idx,
                    len(images_data),
                    tenant_id,
                ): (idx, img_data)
                for idx, img_data in enumerate(images_data)
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_image):
                idx, img_data = future_to_image[future]
                try:
                    result = future.result()
                    results.append((idx, result))
                except Exception as e:
                    logger.error(f"Exception in parallel image processing: {str(e)}")
                    results.append((idx, {
                        'success': False,
                        'description': "Description could not be generated for this image.",
                        'page_num': img_data['page_num'],
                        'image_index': img_data['image_index_on_page'],
                        'error': str(e)
                    }))
        
        # Sort results by original index to maintain order
        results.sort(key=lambda x: x[0])
        return [r[1] for r in results]

    def _filter_relevant_images(self, images_data: List[Dict]) -> List[Dict]:
        """Filter out small/irrelevant images like logos, icons, and duplicates."""
        import hashlib
        
        filtered = []
        for img in images_data:
            image_bytes = img['image_bytes']
            
            # Skip small images (likely icons/logos)
            if len(image_bytes) < self.image_min_size:
                logger.warning(f"Skipping small image ({len(image_bytes)} bytes) on page {img['page_num']}")
                continue
            
            # Skip duplicate images (same hash)
            img_hash = hashlib.md5(image_bytes).hexdigest()
            if img_hash in self.processed_image_hashes:
                logger.warning(f"Skipping duplicate image on page {img['page_num']}")
                continue
            
            self.processed_image_hashes.add(img_hash)
            filtered.append(img)
        
        logger.info(f"Filtered images: {len(images_data)} -> {len(filtered)} (removed {len(images_data) - len(filtered)})")
        return filtered
    
    def _extract_images_with_context(self, pdf_path: Path, context_words: int = 50) -> List[Dict]:
        """Extract images and their surrounding text context from a PDF."""
        if not self.process_images:
            logger.info("Image processing disabled, skipping image extraction")
            return []
        
        images_data = []
        doc = fitz.open(pdf_path)

        for page_num, page in enumerate(doc, 1):
            image_list = page.get_images(full=True)
            text_content = page.get_text("text")
            words = text_content.split()

            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                
                # Find image position to get context
                img_rects = page.get_image_rects(img)
                if not img_rects:
                    continue
                img_rect = img_rects[0]
                
                # A simple way to find surrounding text is to just take text from the page
                # A more advanced method would be to find text physically close to the image rect
                # For now, we take N words from the page as general context.
                # This can be improved.
                context = " ".join(words[:context_words]) # Simplified context

                images_data.append({
                    'image_bytes': image_bytes,
                    'context': context,
                    'page_num': page_num,
                    'image_index_on_page': img_index
                })
        
        doc.close()
        
        # Filter images before returning
        return self._filter_relevant_images(images_data)

    # def process_file(self, file_path: Path) -> List[Dict[str, str]]:
    #     """Process a file with enhanced content type handling and chunking."""
    #     if file_path.suffix.lower() != '.pdf':
    #         raise ValueError(f"Unsupported file type: {file_path.suffix}")

    #     # Extract all content
    #     with open(file_path, 'rb') as file:
    #         pdf_reader = PyPDF2.PdfReader(file)
    #         text_contents = self._extract_text_by_page(pdf_reader)
    #         tables_data = self._extract_tables(file_path)
    #         images_data = self._extract_images_with_context(file_path)

    #     return processed_chunks
    # def process_file(self, file_path: Path) -> str:
    #     """Process a file and return all content as combined text."""
    #     if file_path.suffix.lower() != '.pdf':
    #         raise ValueError(f"Unsupported file type: {file_path.suffix}")

    #     # Extract all content
    #     with open(file_path, 'rb') as file:
    #         pdf_reader = PyPDF2.PdfReader(file)
    #         text_contents = self._extract_text_by_page(pdf_reader)
    #         tables_data = self._extract_tables(file_path)
    #         images_data = self._extract_images_with_context(file_path)

    #     # Combine all content into text format
    #     combined_text = []
        
    #     # Add text content
    #     for text_content in text_contents:
    #         combined_text.append(f"--- Page {text_content.page_num} ---")
    #         combined_text.append(text_content.content)
    #         combined_text.append("")  # Empty line for spacing
        
    #     # # Add tables as text
    #     # for table_data in tables_data:
    #     #     combined_text.append(f"--- Table on Page {table_data['page_num']} ---")
    #     #     combined_text.append(table_data['table'].to_string())
    #     #     combined_text.append("")  # Empty line for spacing
        
    #     # # Add image descriptions
    #     # if images_data:
    #     #     if len(images_data) > 1:
    #     #         image_results = self._process_images_parallel(images_data)
    #     #     else:
    #     #         print(f"Processing single image sequentially")
    #     #         image_results = [self._process_single_image(images_data[0], 0, 1)]
            
    #     #     for result in image_results:
    #     #         combined_text.append(f"--- Image on Page {result['page_num']} ---")
    #     #         combined_text.append(f"Image Description: {result['description']}")
    #     #         combined_text.append("")  # Empty line for spacing
        
    #     # Join all text with newlines
    #     # return "\n".join(combined_text)
    #     return {
    #             'url': url,
    #             'status_code': 503,  # Service Unavailable might be more appropriate than None
    #             'text': 'ERROR: All scraping attempts failed',
    #             'html': None,
    #             'error': 'Max retry attempts exceeded',
    #             'attempts': max_attempts,
    #             'created_at': datetime.now(timezone.utc).isoformat(),
    #             'elements': []
    #         }





    def _is_url(self, path: str) -> bool:
        """Check if the given path is a URL."""
        try:
            result = urlparse(str(path))
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    async def _download_file(self, url: str, temp_dir: str = None) -> str:
        return await Storage.download_to_temp(url, suffix='.pdf', temp_dir=temp_dir)

    async def process_file(self, file_path: Path, tenant_id: Optional[str] = None, **kwargs) -> Dict:
        """Process a file and return all content as combined text.
        
        If file_path is a URL, downloads it to a temporary file first,
        processes it, and then cleans up the temporary file.
        """
        from datetime import datetime, timezone
        
        file_path_str = str(file_path)
        temp_file_path = None
        is_url = self._is_url(file_path_str)
        
        try:
            # If it's a URL, download to temporary file
            if is_url:
                logger.info(f"Detected URL, downloading from: {file_path_str}")
                temp_file_path = await self._download_file(file_path_str)
                actual_file_path = Path(temp_file_path)
                logger.info(f"Downloaded to temporary file: {temp_file_path}")
            else:
                actual_file_path = Path(file_path)
            
            # Validate file extension
            if actual_file_path.suffix.lower() != '.pdf':
                raise ValueError(f"Unsupported file type: {actual_file_path.suffix}")

            # Extract all content (PyPDF2 first, fallback to pdfplumber)
            text_contents = []
            try:
                with open(actual_file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    text_contents = self._extract_text_pypdf2(pdf_reader)
            except Exception as e:
                logger.warning(f"PyPDF2 failed, falling back to pdfplumber: {e}", exc_info=True)
                text_contents = self._extract_text_pdfplumber(actual_file_path)

            logger.info("*"*40)
            logger.info(f"Extracted text from {len(text_contents)} pages")

                # tables_data = self._extract_tables(actual_file_path)
                # images_data = self._extract_images_with_context(actual_file_path)

            # Combine all content into text format
            # combined_text = []
            
            # Add text content
            # for text_content in text_contents:
            #     combined_text.append(f"--- Page {text_content.page_num} ---")
            #     combined_text.append(text_content.content)
            #     combined_text.append("")  # Empty line for spacing
            
            # # Join all text with newlines
            # final_text = "\n".join(combined_text)
            
            # Return success response
            pages = []
            text_parts = []
            for tc in text_contents:
                text_parts.append(tc.content)
                pages.append({'page_num': tc.page_num, 'text': tc.content})
            return {
                'file_path': file_path_str,
                'status_code': 200,
                'text': '\n\n'.join(text_parts),
                'pages': pages,
                'html': None,
                'error': None,
                'attempts': 1,
                'created_at': datetime.now(timezone.utc).isoformat(),
                'elements': []
            }
            
        except Exception as e:
            # Return error response
            return {
                'file_path': file_path_str,
                'status_code': 503,
                'text': f'ERROR: PDF processing failed - {str(e)}',
                'html': None,
                'error': str(e),
                'attempts': 1,
                'created_at': datetime.now(timezone.utc).isoformat(),
                'elements': []
            }
        finally:
            # Clean up temporary file if it was downloaded
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                    logger.info(f"Cleaned up temporary file: {temp_file_path}")
                except Exception as cleanup_error:
                    logger.warning(f"Failed to clean up temporary file {temp_file_path}: {cleanup_error}")

    async def _extract_with_landingai(self, actual_file_path: Path) -> Dict:
        """Run LandingAI ADE parsing and return extracted text, elements, and media."""
        media_urls = []

        # Init LandingAI ADE client
        api_key = os.getenv("VISION_AGENT_API_KEY")
        if not api_key:
            raise ValueError("VISION_AGENT_API_KEY not set")

        client = LandingAIADE(apikey=api_key)

        logger.info("Parsing PDF using LandingAI ADE")

        # Parse PDF
        parse_response: ParseResponse = client.parse(
            document=actual_file_path,
            model="dpt-2",
        )

        logger.info("Parsing completed")
        logger.info(f"Job ID: {parse_response.metadata.job_id}")
        # logger.info(f"Total Pages: {len(parse_response.splits)}")
        logger.info(f"Total Chunks: {len(parse_response.chunks)}")

        # Extract chunk markdown and upload figures
        chunk_texts = []
        elements = []
        for idx, chunk in enumerate(parse_response.chunks):
            chunk_texts.append(chunk.markdown)
            chunk_type = getattr(chunk, "type", None) or getattr(chunk, "chunk_type", None) or getattr(chunk, "class_", None)
            chunk_id = getattr(chunk, "id", None) or getattr(chunk, "chunk_id", None) or f"chunk_{idx + 1}"

            if chunk_type == "text":
                grounding = getattr(chunk, "grounding", None)
                if grounding:
                    box = getattr(grounding, "box", None) if not isinstance(grounding, dict) else grounding.get("box")
                    page = getattr(grounding, "page", None) if not isinstance(grounding, dict) else grounding.get("page")
                    if box is not None and page is not None:
                        try:
                            if isinstance(box, dict):
                                normalized_box = {
                                    "left": box.get("left"),
                                    "top": box.get("top"),
                                    "right": box.get("right"),
                                    "bottom": box.get("bottom")
                                }
                            else:
                                normalized_box = {
                                    "left": box.left,
                                    "top": box.top,
                                    "right": box.right,
                                    "bottom": box.bottom
                                }
                            text_color = self._extract_text_color_from_pdf(
                                str(actual_file_path),
                                page,
                                box=normalized_box
                            )
                            if text_color:
                                chunk_texts[idx] += f"\n{chunk_id}_text_color: {text_color}"
                        except Exception as e:
                            logger.warning(f"Failed to extract text color for chunk {chunk_id}: {str(e)}")

            if chunk_type == "figure":
                grounding = getattr(chunk, "grounding", None)
                if grounding:
                    box = getattr(grounding, "box", None) if not isinstance(grounding, dict) else grounding.get("box")
                    page = getattr(grounding, "page", None) if not isinstance(grounding, dict) else grounding.get("page")
                    if box is not None and page is not None:
                        try:
                            figure_data_url = await self._extract_figure_from_pdf(
                                str(actual_file_path),
                                page,
                                box={"left": box.left, "top": box.top, "right": box.right, "bottom": box.bottom}
                            )
                            if figure_data_url.startswith("data:image/") and ";base64," in figure_data_url:
                                header, b64_payload = figure_data_url.split(";base64,", 1)
                                file_ext = header.split("/")[1].split(";")[0]
                                figure_bytes = base64.b64decode(b64_payload)
                                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}") as temp_file:
                                    temp_file.write(figure_bytes)
                                    temp_path = temp_file.name
                                try:
                                    destination_path = f"{StorageConfig.PathConfig.MEDIA_PATH}/{chunk_id}.{file_ext}"
                                    figure_url = await Storage.Aws.upload(
                                        source_path=temp_path,
                                        destination_path=destination_path
                                    )
                                    chunk_texts[idx] += f"\n{chunk_id}_figure_url: {figure_url}"
                                    media_urls.append(figure_url)
                                finally:
                                    if os.path.exists(temp_path):
                                        os.unlink(temp_path)
                        except Exception as e:
                            logger.warning(f"Failed to extract/upload figure for chunk {chunk_id}: {str(e)}")

            elements.append(
                {
                    "type": chunk_type or "text",
                    "index": idx,
                    "content": chunk.markdown
                }
            )

        # Combine chunks into final text
        combined_text = []
        for idx, chunk in enumerate(chunk_texts):
            combined_text.append(f"--- Chunk {idx + 1} ---")
            combined_text.append(chunk)
            combined_text.append("")

        final_text = "\n".join(combined_text)
        return {
            "text": final_text,
            "elements": elements,
            "media_urls": media_urls
        }

    async def process_file_complex(self, file_path: Path, tenant_id: Optional[str] = None, **kwargs) -> Dict:
        file_path_str = str(file_path)
        temp_file_path = None
        is_url = self._is_url(file_path_str)

        try:
            # 1. Handle URL → temp file
            if is_url:
                logger.info(f"Detected URL, downloading from: {file_path_str}")
                temp_file_path = await self._download_file(file_path_str)
                actual_file_path = Path(temp_file_path)
                logger.info(f"Downloaded to temporary file: {temp_file_path}")
            else:
                actual_file_path = Path(file_path)

            # 2. Validate file type
            if actual_file_path.suffix.lower() != ".pdf":
                raise ValueError(f"Unsupported file type: {actual_file_path.suffix}")

            extraction = await self._extract_with_landingai(actual_file_path)

            # 7. Return success response
            return {
                "file_path": file_path_str,
                "status_code": 200,
                "text": extraction["text"],
                "html": None,
                "error": None,
                "attempts": 1,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "elements": extraction["elements"],
                "media_urls": extraction["media_urls"]
            }

        except Exception as e:
            logger.exception("LandingAI PDF processing failed")
            return {
                "file_path": file_path_str,
                "status_code": 503,
                "text": f"ERROR: PDF processing failed - {str(e)}",
                "html": None,
                "error": str(e),
                "attempts": 1,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "elements": [],
                "media_urls": []
            }

        finally:
            # 8. Cleanup temp file
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                    logger.info(f"Cleaned up temporary file: {temp_file_path}")
                except Exception as cleanup_error:
                    logger.warning(
                        f"Failed to clean up temporary file {temp_file_path}: {cleanup_error}"
                    )


    async def _extract_figure_from_pdf(
        self,
        pdf_path: str,
        page_number: int,
        box: dict,
        dpi: int = 300
    ):
        """
        Extract region from PDF using normalized bounding box
        that is relative to the rendered page image.
        """

        doc = fitz.open(pdf_path)

        # ⚠️ ADE pages are 0-based (you are correct here)
        page = doc[page_number]

        page_width = page.rect.width
        page_height = page.rect.height

        # X is straightforward
        x0 = box["left"] * page_width
        x1 = box["right"] * page_width

        # Y must be inverted (TOP-LEFT → BOTTOM-LEFT)
        y0 = box["bottom"] * page_height
        y1 = box["top"] * page_height

        clip_rect = fitz.Rect(x0, y0, x1, y1).normalize()

        zoom = dpi / 72
        mat = fitz.Matrix(zoom, zoom)

        pix = page.get_pixmap(
            matrix=mat,
            clip=clip_rect,
            alpha=False
        )

        png_bytes = pix.tobytes("png")
        doc.close()

        b64 = base64.b64encode(png_bytes).decode("utf-8")
        return f"data:image/png;base64,{b64}"
        
    def _extract_text_color_from_pdf(
        self,
        pdf_path: str,
        page_number: int,
        box: dict
    ) -> Optional[str]:
        """
        Extract the dominant text color within a normalized bounding box.
        Returns a hex color string like "#RRGGBB" or None if not found.
        """
        doc = fitz.open(pdf_path)
        try:
            page = doc[page_number]
            page_width = page.rect.width
            page_height = page.rect.height

            x0 = box["left"] * page_width
            x1 = box["right"] * page_width
            y0 = box["bottom"] * page_height
            y1 = box["top"] * page_height

            clip_rect = fitz.Rect(x0, y0, x1, y1).normalize()

            # Render the clipped region to an image
            zoom = 3  # 3x scaling for better text visibility
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, clip=clip_rect, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)

            # Convert to OpenCV BGR
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            # Estimate background as the most frequent color and mask it out
            pixels = img_bgr.reshape(-1, 3)
            if pixels.size == 0:
                return None

            sample = pixels[:: max(1, len(pixels) // 5000)]
            unique, counts = np.unique(sample, axis=0, return_counts=True)
            bg_color = unique[np.argmax(counts)]

            # Mask out background-like pixels
            diff = np.linalg.norm(img_bgr.astype(np.int16) - bg_color.astype(np.int16), axis=2)
            text_mask = diff > 25  # threshold for separating text from background

            text_pixels = img_bgr[text_mask]
            if text_pixels.size == 0:
                return None

            unique_text, text_counts = np.unique(text_pixels, axis=0, return_counts=True)
            dominant_bgr = unique_text[np.argmax(text_counts)]

            b, g, r = dominant_bgr
            return f"#{r:02x}{g:02x}{b:02x}"
        finally:
            doc.close()