"""Essential Phase 2 unit tests for text cleaning, page-span chunking, and failure handling."""

import uuid
from pathlib import Path

import pytest

from app.db.models.document_page import DocumentPage
from app.db.models.enums import PageExtractionStatus
from app.ingestion.chunker import chunk_document_pages
from app.ingestion.pdf_extractor import extract_pdf_pages
from app.ingestion.text_cleaner import normalize_page_text


def test_normalize_page_text_preserves_legal_citations_and_paragraphs() -> None:
    raw = (
        "IN THE HIGH COURT OF DELHI\r\n"
        "Section 11(6) of   the Arbitration\xa0and Conciliation Act, 1996.\n\n\n\n"
        "O.M.P. (COMM) 217/2022   dated 22.05.2024."
    )
    cleaned = normalize_page_text(raw)
    assert "Section 11(6) of the Arbitration and Conciliation Act, 1996." in cleaned
    assert "O.M.P. (COMM) 217/2022 dated 22.05.2024." in cleaned
    assert "\n\n" in cleaned
    assert "\n\n\n" not in cleaned


def test_chunk_document_pages_preserves_exact_multipage_offsets() -> None:
    doc_id = uuid.uuid4()
    page1_text = "Paragraph one on page one. " * 90  # ~2430 chars
    page2_text = "Paragraph two on page two. " * 90  # ~2430 chars

    pages = [
        DocumentPage(
            id=uuid.uuid4(),
            document_id=doc_id,
            page_number=1,
            raw_text=page1_text,
            clean_text=page1_text.strip(),
            page_char_count=len(page1_text.strip()),
            extraction_status=PageExtractionStatus.SUCCESS,
        ),
        DocumentPage(
            id=uuid.uuid4(),
            document_id=doc_id,
            page_number=2,
            raw_text=page2_text,
            clean_text=page2_text.strip(),
            page_char_count=len(page2_text.strip()),
            extraction_status=PageExtractionStatus.SUCCESS,
        ),
    ]
    page_by_id = {p.id: p for p in pages}

    chunks = chunk_document_pages(pages)
    assert len(chunks) >= 2
    assert any(len(c.page_spans) == 2 for c in chunks)

    for chunk in chunks:
        for span in chunk.page_spans:
            page = page_by_id[span.document_page_id]
            assert (
                chunk.content[span.passage_start_char : span.passage_end_char]
                == page.clean_text[span.page_start_char : span.page_end_char]
            )


def test_extract_pdf_pages_rejects_corrupt_file(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"NOT_A_VALID_PDF")

    with pytest.raises(ValueError, match="Invalid PDF header"):
        extract_pdf_pages(bad_pdf)
