"""
Document extraction: class + initialization wiring.

This module owns the concrete document extractor facade (`DocumentDataExtractor`)
and a small helper to attach it onto `app.state`, similar to how `ingestion_init`
and `search_init` work.
"""

from typing import Any, Dict, Optional

from fastapi import FastAPI
from app.utils.logger_utils import logger

from .pdf_extract import PdfExtractor
from .csv_extract import CsvExtractor
from .web_scrape import WebScraper
from .xls_extract import ExcelParser
from .pptx_extract import PowerPointExtractor
from .txt_extract import TxtExtractor
from .doc_extract import DocExtractor


class DocumentDataExtractor:
    """
    Extractor wrapper for document-like sources:
    PDF/CSV/TXT/DOC/DOCX/PPT/PPTX/XLS/XLSX and web scraping (HTML).
    """

    def __init__(
        self,
        pdf_extractor: Optional[PdfExtractor] = None,
        csv_extractor: Optional[CsvExtractor] = None,
        web_scraper: Optional[WebScraper] = None,
        excel_scrapper: Optional[ExcelParser] = None,
        powerpoint_extractor: Optional[PowerPointExtractor] = None,
        txt_extractor: Optional[TxtExtractor] = None,
        doc_extractor: Optional[DocExtractor] = None,
    ):
        """
        Initialize facade with injectable extractor instances (good for testing).
        If not provided, create default instances.
        """
        self.pdf = pdf_extractor or PdfExtractor()
        self.csv = csv_extractor or CsvExtractor()
        self.web = web_scraper or WebScraper()
        self.excel = excel_scrapper or ExcelParser()
        self.powerpoint = powerpoint_extractor or PowerPointExtractor()
        self.txt = txt_extractor or TxtExtractor()
        self.doc = doc_extractor or DocExtractor()

    async def extract_pdf(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls PdfExtractor.process_file(...)
        """
        logger.info("Delegating to PdfExtractor...")
        return await self.pdf.process_file(*args, **kwargs)

    async def extract_csv(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls CsvExtractor.process_file(...)
        """
        logger.info("Delegating to CsvExtractor...")
        return await self.csv.process_file(*args, **kwargs)

    async def scrape_website(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls WebScraper.scrape(...)
        """
        return await self.web.scrape(*args, **kwargs)

    async def extract_excel(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls ExcelParser.parse_file(...)
        """
        return await self.excel.parse_file(*args, **kwargs)

    async def extract_powerpoint(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls PowerPointExtractor.process_file(...)
        """
        logger.info("Delegating to PowerPointExtractor...")
        return await self.powerpoint.process_file(*args, **kwargs)

    async def extract_txt(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls TxtExtractor.process_file(...)
        """
        logger.info("Delegating to TxtExtractor...")
        return await self.txt.process_file(*args, **kwargs)

    async def extract_doc(self, *args, **kwargs) -> Dict[str, Any]:
        """
        High-level wrapper that calls DocExtractor.process_file(...)
        Handles DOC and DOCX Word document formats.
        Extracts text from paragraphs, tables, headers, and footers.
        """
        logger.info("Delegating to DocExtractor...")
        return await self.doc.process_file(*args, **kwargs)


def init_document_extraction_state(app: FastAPI) -> None:
    """
    Initialize document extraction dependencies on `app.state`.

    Creates:
    - `app.state.document_data_extractor`
    """
    app.state.document_data_extractor = DocumentDataExtractor()

