"""
Facade for data extraction. Delegates to specific extractor modules.
Keep this file small: just wiring + high-level orchestration.
"""
from typing import Any, Dict, Optional

from langchain_openai import ChatOpenAI
from app.utils.logger_utils import logger

from .document.pdf_extract import PdfExtractor
from .document.csv_extract import CsvExtractor
from .document.web_scrape import WebScraper
from .document.xls_extract import ExcelParser
from .document.pptx_extract import PowerPointExtractor
from .document.txt_extract import TxtExtractor
from .media.audio_extract import AudioExtractor
from .media.video_extract import VideoExtractor
from .document.doc_extract import DocExtractor
from .document.image_extract import ImageExtractor

class DataExtractor:
    # Document types mapping
    DOCUMENT_TYPES = {
        "pdf": "extract_pdf",
        "csv": "extract_csv",
        "xls": "extract_excel",
        "xlsx": "extract_excel",
        "xlsm": "extract_excel",
        "ppt": "extract_powerpoint",
        "pptx": "extract_powerpoint",
        "txt": "extract_txt",
        "doc": "extract_doc",
        "docx": "extract_doc",
        "html": "scrape_website",
        "web": "scrape_website",
        # Images
        "jpg": "extract_image",
        "jpeg": "extract_image",
        "png": "extract_image",
        "gif": "extract_image",
        "bmp": "extract_image",
        "tif": "extract_image",
        "tiff": "extract_image",
        "svg": "extract_image",
        "webp": "extract_image",
    }
    
    # Media types mapping
    MEDIA_TYPES = {
        # Audio
        "mp3": "extract_audio",
        "wav": "extract_audio",
        "m4a": "extract_audio",
        "flac": "extract_audio",
        "aac": "extract_audio",
        "ogg": "extract_audio",
        "wma": "extract_audio",
        "aiff": "extract_audio",
        
        # Video
        "mp4": "extract_video",
        "avi": "extract_video",
        "mov": "extract_video",
        "mkv": "extract_video",
        "flv": "extract_video",
        "wmv": "extract_video",
        "webm": "extract_video",
        "m4v": "extract_video",
        "3gp": "extract_video",
        "ogv": "extract_video",
        "gp3": "extract_video",
        "ts": "extract_video",
    }
    
    def __init__(self, pdf_extractor: Optional[PdfExtractor] = None,
        csv_extractor: Optional[CsvExtractor] = None,
        web_scraper: Optional[WebScraper] = None,
        excel_scrapper: Optional[ExcelParser]=None,
        powerpoint_extractor: Optional[PowerPointExtractor]=None,
        txt_extractor: Optional[TxtExtractor]=None,
        audio_extractor: Optional[AudioExtractor]=None,
        video_extractor: Optional[VideoExtractor]=None,
        doc_extractor: Optional[DocExtractor]=None,
        image_extractor: Optional[ImageExtractor]=None,
        llm_provider: Optional[str]=None
        ):

        """
        Initialize facade with injectable extractor instances (good for testing).
        If not provided, create default instances.
        """
        self.pdf = pdf_extractor or PdfExtractor(llm_provider=llm_provider)
        self.csv = csv_extractor or CsvExtractor()
        self.web = web_scraper or WebScraper()
        self.excel = excel_scrapper or ExcelParser()
        self.powerpoint = powerpoint_extractor or PowerPointExtractor()
        self.txt = txt_extractor or TxtExtractor()
        self.audio = audio_extractor or AudioExtractor()
        self.video = video_extractor or VideoExtractor()
        self.doc = doc_extractor or DocExtractor()
        self.image = image_extractor or ImageExtractor()

    async def extract(self, data_type: str, **kwargs) -> Dict[str, Any]:
        """
        Unified extraction method that routes to the appropriate extractor based on data type.
        
        Args:
            data_type: The type of data to extract (pdf, csv, audio, video, etc.)
            **kwargs: Arguments to pass to the specific extractor method
            
        Returns:
            Extracted data dictionary
            
        Raises:
            ValueError: If data_type is not supported
        """
        data_type_lower = data_type.lower()
        logger.info(f"DataExtractor: Received request to extract data of type: {data_type_lower}")
        
        # Check document types
        if data_type_lower in self.DOCUMENT_TYPES:
            method_name = self.DOCUMENT_TYPES[data_type_lower]
            method = getattr(self, method_name)
            return await method(**kwargs)
        
        # Check media types
        if data_type_lower in self.MEDIA_TYPES:
            method_name = self.MEDIA_TYPES[data_type_lower]
            method = getattr(self, method_name)
            return await method(**kwargs)
        
        raise ValueError(f"Unsupported data_type: {data_type}")

    async def extract_pdf(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls PdfExtractor.extract(...)
        Team will implement concrete behaviour inside PdfExtractor.
        """

        logger.info("Delegating to PdfExtractor Complex...")

        agent_id = kwargs.pop("agent_id")
        if agent_id=='6fdca190-4022-4148-8c7f-19ccb85a369e':
            return await self.pdf.process_file_complex(*args, **kwargs)
        else:
            return await self.pdf.process_file(*args, **kwargs)

    async def extract_csv(self, *args, **kwargs):
        """
        High-level wrapper that calls CSVParser.extract(...)
        """
        logger.info("Delegating to CsvExtractor...")
        return await self.csv.process_file(*args, **kwargs)

    async def scrape_website(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls WebScraper.scrape(...)
        """
        return await self.web.scrape(*args, **kwargs)
    async def extract_excel(self, *args, **kwargs):
        """
        High-level wrapper that calls ExcelParser.extract(...)
        """
        return await self.excel.parse_file(*args, **kwargs)

    async def extract_powerpoint(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls PowerPointExtractor.extract(...)
        """
        logger.info("Delegating to PowerPointExtractor...")
        return await self.powerpoint.process_file(*args, **kwargs)

    async def extract_txt(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls TxtExtractor.extract(...)
        """
        logger.info("Delegating to TxtExtractor...")
        return await self.txt.process_file(*args, **kwargs)
    async def extract_audio(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls AudioExtractor.extract(...)
        Handles MP3, WAV, M4A, FLAC, and other audio formats.
        Transcribes audio to text using OpenAI Whisper or local Whisper model.
        """
        logger.info("Delegating to AudioExtractor...")
        return await self.audio.process_file(*args, **kwargs)

    async def extract_video(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls VideoExtractor.extract(...)
        Handles MP4, AVI, MOV, MKV, FLV, WMV, WEBM, and other video formats.
        Extracts audio from video and transcribes to text using OpenAI Whisper or local Whisper model.
        """
        logger.info("Delegating to VideoExtractor...")
        return await self.video.process_file(*args, **kwargs)

    async def extract_doc(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls DocExtractor.extract(...)
        Handles DOC and DOCX Word document formats.
        Extracts text from paragraphs, tables, headers, and footers.
        """
        logger.info("Delegating to DocExtractor...")
        return await self.doc.process_file(*args, **kwargs)

    async def extract_image(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls ImageExtractor.process_file(...)
        Handles JPG, JPEG, PNG, GIF, BMP, TIF, TIFF, and SVG image formats.
        Extracts text via OCR and generates descriptions via Vision AI.
        """
        logger.info("Delegating to ImageExtractor...")
        return await self.image.process_file(*args, **kwargs)