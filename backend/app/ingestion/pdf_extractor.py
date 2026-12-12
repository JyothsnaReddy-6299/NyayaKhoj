"""PyMuPDF page-by-page PDF text extractor with empty-page and OCR flagging."""

from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.db.models.enums import PageExtractionStatus
from app.ingestion.text_cleaner import normalize_page_text

MIN_AVG_CHARS_PER_PAGE_FOR_OCR = 100
MIN_TOTAL_CHARS_FOR_OCR = 200


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from a single 1-indexed physical PDF page."""

    page_number: int
    raw_text: str
    clean_text: str
    page_char_count: int
    extraction_status: PageExtractionStatus


@dataclass(frozen=True)
class ExtractedPdfResult:
    """Complete extraction result for a PDF file."""

    page_count: int
    pages: list[ExtractedPage]
    empty_page_count: int
    failed_page_count: int
    total_clean_chars: int
    needs_ocr: bool


def extract_pdf_pages(pdf_path: Path) -> ExtractedPdfResult:
    """Extract text page by page using PyMuPDF, preserving 1-based physical page numbers."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    with pdf_path.open("rb") as handle:
        header = handle.read(5)
    if header != b"%PDF-":
        raise ValueError(f"Invalid PDF header in file: {pdf_path.name}")

    pages: list[ExtractedPage] = []
    empty_page_count = 0
    failed_page_count = 0
    total_clean_chars = 0

    with pymupdf.open(pdf_path) as doc:
        page_count = len(doc)
        for page_index in range(page_count):
            physical_page = page_index + 1
            try:
                page = doc.load_page(page_index)
                raw_text = page.get_text("text") or ""
                clean_text = normalize_page_text(raw_text)
                char_count = len(clean_text)

                if char_count == 0:
                    status = PageExtractionStatus.EMPTY
                    empty_page_count += 1
                else:
                    status = PageExtractionStatus.SUCCESS
                    total_clean_chars += char_count

                pages.append(
                    ExtractedPage(
                        page_number=physical_page,
                        raw_text=raw_text,
                        clean_text=clean_text,
                        page_char_count=char_count,
                        extraction_status=status,
                    )
                )
            except Exception:
                failed_page_count += 1
                pages.append(
                    ExtractedPage(
                        page_number=physical_page,
                        raw_text="",
                        clean_text="",
                        page_char_count=0,
                        extraction_status=PageExtractionStatus.FAILED,
                    )
                )

    avg_chars = (total_clean_chars / page_count) if page_count > 0 else 0.0
    needs_ocr = (
        page_count == 0
        or empty_page_count == page_count
        or total_clean_chars < MIN_TOTAL_CHARS_FOR_OCR
        or avg_chars < MIN_AVG_CHARS_PER_PAGE_FOR_OCR
        or empty_page_count > (page_count / 2)
    )

    return ExtractedPdfResult(
        page_count=page_count,
        pages=pages,
        empty_page_count=empty_page_count,
        failed_page_count=failed_page_count,
        total_clean_chars=total_clean_chars,
        needs_ocr=needs_ocr,
    )
