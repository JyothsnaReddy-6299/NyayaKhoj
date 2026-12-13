"""Unit tests for deterministic metadata extraction, conservative classification, and idempotency."""

from __future__ import annotations

import uuid
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.db.models.document import Document
from app.db.models.document_metadata import DocumentMetadata
from app.db.models.document_page import DocumentPage
from app.db.models.enums import (
    CommercialStatus,
    DocumentType,
    ExtractionMethod,
    PageExtractionStatus,
    ProcessingStatus,
)
from app.ingestion.metadata_extractor import extract_document_metadata
from app.ingestion.metadata_service import (
    _metadata_matches_current,
    enrich_document_in_session,
)


def _make_doc(
    *,
    court_name: str | None = "High Court of Delhi",
    year: int | None = 2024,
    case_title: str | None = None,
    case_type: str | None = None,
    case_number: str | None = None,
    bench_label: str | None = "Delhi",
    disposal_nature: str | None = None,
    commercial_status: CommercialStatus = CommercialStatus.CANDIDATE,
    needs_ocr: bool = False,
    is_human_reviewed: bool = False,
) -> Document:
    return Document(
        id=uuid.uuid4(),
        original_filename="TEST_DOC.pdf",
        local_filename="TEST_DOC.pdf",
        relative_path="judgments/TEST_DOC.pdf",
        sha256_hash="a" * 64,
        file_size_bytes=1234,
        court_name=court_name,
        bench_label=bench_label,
        year=year,
        case_title=case_title,
        case_type=case_type,
        case_number=case_number,
        disposal_nature=disposal_nature,
        document_type=DocumentType.UNKNOWN,
        commercial_status=commercial_status,
        is_human_reviewed=is_human_reviewed,
        processing_status=ProcessingStatus.CHUNKED,
        needs_ocr=needs_ocr,
    )


def _make_page(doc_id: uuid.UUID, page_number: int, text: str) -> DocumentPage:
    return DocumentPage(
        id=uuid.uuid4(),
        document_id=doc_id,
        page_number=page_number,
        raw_text=text,
        clean_text=text,
        page_char_count=len(text),
        extraction_status=PageExtractionStatus.SUCCESS,
    )


def test_hc_judgment_extracts_parties_advocates_date_statutes_and_provenance() -> None:
    doc = _make_doc(
        case_title="ARB. A. (COMM.)/17/2024 of RAMKY INFRASTRUCTURE LTD Vs NHIDCL",
        case_type="ARB. A. (COMM.)",
        case_number="ARB. A. (COMM.)/17/2024",
    )
    seed_meta = DocumentMetadata(
        document_id=doc.id,
        version=1,
        is_current=True,
        extraction_method=ExtractionMethod.PARQUET_SEED,
        judges=["HON'BLE MR. JUSTICE PRATEEK JALAN"],
        petitioners=[],
        respondents=[],
        dispute_category="Infrastructure contract / arbitration",
    )
    p1 = (
        "IN THE HIGH COURT OF DELHI AT NEW DELHI\n"
        "Decided on: 01st April, 2024\n"
        "RAMKY INFRASTRUCTURE LTD\n"
        ".....Petitioner\n"
        "Through: Mr. Suhail Dutt, Sr. Advocate with Mr. Gaurav Puri, Advocates.\n"
        "versus\n"
        "NHIDCL\n"
        ".....Respondent\n"
        "Through: Ms. Ruchira Gupta, Advocate.\n"
        "CORAM:\n"
        "HON'BLE MR. JUSTICE PRATEEK JALAN\n"
        "1. This appeal under Section 37(2)(b) of the Arbitration and Conciliation Act, 1996 "
        "challenges an order passed under Section 17 regarding invocation of unconditional bank guarantees.\n"
        + ("Detailed judicial analysis of contract and bank guarantee jurisprudence. " * 25)
    )
    p2 = (
        "33. For the reasons aforesaid, no ground for interference is made out.\n"
        "34. Hence, the appeal is dismissed with no order as to costs.\n"
        "PRATEEK JALAN, J\n"
        "APRIL 1, 2024\n"
        "The Order is downloaded from the DHC Server on 16/12/2024 at 14:29:46\n"
    )
    pages = [_make_page(doc.id, 1, p1), _make_page(doc.id, 2, p2)]

    result = extract_document_metadata(doc, pages, current_metadata=seed_meta)

    assert result.petitioners == ["RAMKY INFRASTRUCTURE LTD"]
    assert result.respondents == ["NHIDCL"]
    assert "Mr. Suhail Dutt" in result.advocates["petitioner"]
    assert "Ms. Ruchira Gupta" in result.advocates["respondent"]
    assert result.extracted_order_date == date(2024, 4, 1)
    assert "Arbitration and Conciliation Act, 1996" in result.statutes_cited
    assert any(sec.startswith("Section 37(2)(b)") for sec in result.sections_cited)
    assert result.disposal_nature == "Dismissed"
    assert result.document_type == DocumentType.FINAL_JUDGMENT
    assert "Page 2" in result.document_type_basis
    # Existing human-seeded dispute category is preserved
    assert result.dispute_category == "Infrastructure contract / arbitration"
    # Field provenance records page numbers
    assert result.field_provenance_json["extracted_order_date"]["page_number"] == 1
    assert result.field_provenance_json["document_type"]["page_number"] == 2


def test_sc_judgment_enriches_case_type_and_coram_without_clobbering_neutral_citation() -> None:
    doc = _make_doc(
        court_name="Supreme Court of India",
        year=2016,
        bench_label=None,
        case_title="ALL INDIA POWER ENGINEER FEDERATION versus SASAN POWER LTD.",
        case_type=None,
        case_number="2016 INSC 1114",
        disposal_nature="Appeal(s) allowed",
        commercial_status=CommercialStatus.UNVERIFIED,
    )
    seed_meta = DocumentMetadata(
        document_id=doc.id,
        version=1,
        is_current=True,
        extraction_method=ExtractionMethod.PARQUET_SEED,
        judges=["KURIAN JOSEPH"],
        petitioners=["ALL INDIA POWER ENGINEER FEDERATION"],
        respondents=["SASAN POWER LTD."],
        dispute_category=None,
    )
    p1 = (
        "[2016] 9 S.C.R. 901\n"
        "ALL INDIA POWER ENGINEER FEDERATION\n"
        "v.\n"
        "SASAN POWER LTD.\n"
        "(Civil Appeal Nos. 5881-5882 of 2016)\n"
        "DECEMBER 08, 2016\n"
        "[KURIAN JOSEPH AND R.F. NARIMAN, JJ.]\n"
        "ELECTRICITY ACT, 2003:\n"
        "Issue No. 1: Whether tariff waiver under the PPA offends public interest?\n"
        + ("Discussion of Electricity Act, 2003 and regulatory powers under Mines and Minerals (Regulation and Development) Act, 1957. " * 20)
    )
    p2 = "In the result, the appeals are allowed with no order as to costs.\nAppeals allowed."
    pages = [_make_page(doc.id, 1, p1), _make_page(doc.id, 2, p2)]

    result = extract_document_metadata(doc, pages, current_metadata=seed_meta)

    assert result.case_type == "Civil Appeal"
    # Existing INSC identifier stays intact
    assert result.case_number == "2016 INSC 1114"
    assert result.bench_label is None
    assert "KURIAN JOSEPH" in result.judges
    assert "R.F. NARIMAN" in result.judges
    assert result.extracted_order_date == date(2016, 12, 8)
    assert "Electricity Act, 2003" in result.statutes_cited
    # Unmatched trailing parenthesis fragments are never accepted
    assert all(s.count("(") == s.count(")") for s in result.statutes_cited)
    assert result.dispute_category == "Energy & Regulatory"
    assert any("tariff waiver" in issue for issue in result.legal_issues)
    assert result.document_type == DocumentType.FINAL_JUDGMENT


def test_conservative_classification_handles_procedural_ocr_sparse_and_interim_cases() -> None:
    # 1. Explicit withdrawal on back page -> procedural_order
    doc_proc = _make_doc(year=2025, case_type="ARB.P.")
    pages_proc = [
        _make_page(
            doc_proc.id,
            1,
            "O R D E R\n20.03.2025\n1. Learned counsel seeks permission to withdraw.\n"
            "3. The petition is disposed of as withdrawn, along with pending application(s).\n"
            "The Order is downloaded from the DHC Server on 24/03/2025 at 14:28:59",
        )
    ]
    res_proc = extract_document_metadata(doc_proc, pages_proc)
    assert res_proc.document_type == DocumentType.PROCEDURAL_ORDER
    assert res_proc.extracted_order_date == date(2025, 3, 20)

    # 2. Passing mention of "permission to withdraw" on page 1 of a 5-page merits appeal is NOT procedural_order
    doc_merits = _make_doc(court_name="Supreme Court of India", year=2021, bench_label=None)
    pages_merits = [
        _make_page(
            doc_merits.id,
            1,
            "Facts note an earlier permission to withdraw was moved before the trial court.\n"
            + ("Substantive analysis of Section 89 of Code of Civil Procedure, 1908. " * 25),
        ),
        _make_page(doc_merits.id, 2, "The appeal is dismissed with no order as to costs."),
    ]
    res_merits = extract_document_metadata(doc_merits, pages_merits)
    assert res_merits.document_type == DocumentType.FINAL_JUDGMENT

    # 3. OCR flagged or sparse text -> unknown without fabricated dates/disposal
    doc_ocr = _make_doc(needs_ocr=True, year=None)
    res_ocr = extract_document_metadata(doc_ocr, [_make_page(doc_ocr.id, 1, "J U D G M E N T")])
    assert res_ocr.document_type == DocumentType.UNKNOWN
    assert res_ocr.extracted_order_date is None
    assert res_ocr.outcome_summary is None

    # 4. Non-final prima facie reservation -> interim_order (or unknown for appeals), never final_judgment
    doc_int = _make_doc(case_type="CS(COMM)", year=2024)
    pages_int = [
        _make_page(doc_int.id, 1, "Application under Order XXXIX Rules 1 and 2 CPC.\n" + ("Reasoning " * 150)),
        _make_page(
            doc_int.id,
            2,
            "Needless to state that observations in this order are only prima facie in nature.\n"
            "List the suit on 18.09.2024.",
        ),
    ]
    res_int = extract_document_metadata(doc_int, pages_int)
    assert res_int.document_type == DocumentType.INTERIM_ORDER


def test_enrichment_service_preserves_human_reviewed_and_is_idempotent() -> None:
    doc = _make_doc(
        case_title="CS(COMM)/10/2024 of ALPHA LTD Vs BETA LTD",
        case_type="CS(COMM)",
        case_number="CS(COMM)/10/2024",
    )
    pages = [
        _make_page(
            doc.id,
            1,
            "Decided on: 10.02.2024\n" + ("Commercial Courts Act, 2015 claim reasoning. " * 40),
        ),
        _make_page(doc.id, 2, "The suit is decreed accordingly.\n10.02.2024"),
    ]
    extracted = extract_document_metadata(doc, pages)

    # Apply extracted state onto document + DETERMINISTIC_RULES current metadata
    doc.extracted_order_date = extracted.extracted_order_date
    doc.disposal_nature = extracted.disposal_nature
    doc.document_type = extracted.document_type
    doc.document_type_basis = extracted.document_type_basis
    cur_meta = DocumentMetadata(
        document_id=doc.id,
        version=2,
        is_current=True,
        extraction_method=ExtractionMethod.DETERMINISTIC_RULES,
        judges=extracted.judges,
        petitioners=extracted.petitioners,
        respondents=extracted.respondents,
        advocates=extracted.advocates,
        statutes_cited=extracted.statutes_cited,
        sections_cited=extracted.sections_cited,
        case_citations_mentioned=extracted.case_citations_mentioned,
        legal_issues=extracted.legal_issues,
        dispute_category=extracted.dispute_category,
        outcome_summary=extracted.outcome_summary,
    )

    assert _metadata_matches_current(doc, cur_meta, extracted) is True

    mock_session = MagicMock()
    with (
        patch("app.ingestion.metadata_service.DocumentRepository") as mock_doc_repo_cls,
        patch("app.ingestion.metadata_service.DocumentMetadataRepository") as mock_meta_repo_cls,
        patch("app.ingestion.metadata_service.DocumentPageRepository") as mock_page_repo_cls,
        patch("app.ingestion.metadata_service.CitationRepository") as mock_cit_repo_cls,
    ):
        mock_doc_repo_cls.return_value.get_by_id.return_value = doc
        mock_meta_repo_cls.return_value.get_current_for_document.return_value = cur_meta
        mock_page_repo_cls.return_value.list_by_document.return_value = pages
        mock_cit_repo_cls.return_value.list_occurrences_by_source.return_value = []

        outcome, _ = enrich_document_in_session(mock_session, document_id=doc.id)
        assert outcome == "skipped_unchanged"
        mock_meta_repo_cls.return_value.add_new_version.assert_not_called()

        # Human-reviewed document must never be overwritten even with force=True
        doc.is_human_reviewed = True
        outcome_hr, _ = enrich_document_in_session(mock_session, document_id=doc.id, force=True)
        assert outcome_hr == "skipped_human_reviewed"
        mock_doc_repo_cls.return_value.update_extracted_metadata.assert_not_called()
        mock_meta_repo_cls.return_value.add_new_version.assert_not_called()
