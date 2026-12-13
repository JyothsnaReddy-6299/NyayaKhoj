"""Focused backend tests for document catalog and grounded two-judgment comparison."""

from __future__ import annotations

import uuid
from contextlib import nullcontext
from dataclasses import dataclass

from fastapi.testclient import TestClient

from app.api.deps import get_document_comparison_service
from app.api.v1.documents import get_db_session_factory
from app.core.config import Settings, clear_settings_cache
from app.db.models.document import Document
from app.db.models.document_metadata import DocumentMetadata
from app.db.models.document_page import DocumentPage
from app.db.models.enums import CommercialStatus, DocumentType, PageExtractionStatus, ProcessingStatus
from app.db.models.passage import Passage
from app.db.models.passage_page_span import PassagePageSpan
from app.db.repositories.document_repository import _escape_like_pattern
from app.generation.citation_verifier import validate_and_ground_comparison
from app.generation.compare_prompt_builder import (
    build_compare_messages,
    format_compare_evidence_block,
)
from app.generation.compare_schemas import (
    LLMCaseDetailsBlock,
    LLMCompareRawResponse,
    LLMDifferenceItem,
    LLMDocumentPointsBlock,
    LLMDocumentTextBlock,
    LLMOverallComparisonBlock,
    LLMSimilarityItem,
)
from app.generation.compare_service import (
    ComparisonDocumentNotFoundError,
    DocumentComparisonService,
    IdenticalDocumentsError,
    _rank_middle_indices,
    _redistribute_unused_budget,
)
from app.generation.exceptions import MalformedModelOutputError
from app.generation.groq_client import GroqAnswerClient
from app.generation.prompt_builder import estimate_messages_tokens
from app.generation.schemas import EvidencePassage, LLMCitationCandidate
from app.main import create_app


def _make_doc(
    *,
    filename: str,
    court: str = "High Court of Delhi",
    year: int = 2024,
    case_number: str = "O.M.P.(COMM) 10/2024",
    case_title: str = "Alpha Ltd v. Beta Corp",
    needs_ocr: bool = False,
    processing_status: ProcessingStatus = ProcessingStatus.CHUNKED,
    page_count: int = 4,
) -> Document:
    return Document(
        id=uuid.uuid4(),
        original_filename=filename,
        local_filename=f"{year}_{filename}",
        relative_path=f"judgments/selected_2024_2025/{year}_{filename}",
        sha256_hash=uuid.uuid4().hex * 2,
        file_size_bytes=12000,
        page_count=page_count,
        court_name=court,
        aws_bench="dhcdb",
        year=year,
        case_title=case_title,
        case_type="O.M.P.(COMM)",
        case_number=case_number,
        disposal_nature="DISPOSED OFF",
        document_type=DocumentType.UNKNOWN,
        commercial_status=CommercialStatus.CANDIDATE,
        processing_status=processing_status,
        needs_ocr=needs_ocr,
    )


def _make_passage(
    *,
    passage_id: int,
    doc: Document,
    chunk_index: int,
    page_number: int,
    content: str,
) -> Passage:
    page = DocumentPage(
        id=uuid.uuid4(),
        document_id=doc.id,
        page_number=page_number,
        raw_text=content,
        clean_text=content,
        page_char_count=len(content),
        extraction_status=PageExtractionStatus.SUCCESS,
    )
    passage = Passage(
        id=passage_id,
        document_id=doc.id,
        content=content,
        content_hash=uuid.uuid4().hex * 2,
        chunk_index=chunk_index,
        start_char=0,
        end_char=len(content),
    )
    passage.document = doc
    span = PassagePageSpan(
        passage_id=passage_id,
        document_page_id=page.id,
        passage_start_char=0,
        passage_end_char=len(content),
        page_start_char=0,
        page_end_char=len(content),
    )
    span.document_page = page
    passage.page_spans = [span]
    return passage


@dataclass
class _StubSessionFactory:
    def __call__(self):
        return nullcontext(object())


def _patch_repos(
    monkeypatch,
    *,
    docs: dict[uuid.UUID, Document],
    passages_by_doc: dict[uuid.UUID, list[Passage]],
    meta_by_doc: dict[uuid.UUID, DocumentMetadata] | None = None,
) -> None:
    meta_map = meta_by_doc or {}

    class _FakeDocRepo:
        def __init__(self, _session) -> None:
            pass

        def get_by_id(self, doc_id: uuid.UUID):
            return docs.get(doc_id)

    class _FakeMetaRepo:
        def __init__(self, _session) -> None:
            pass

        def get_current_for_document(self, doc_id: uuid.UUID):
            return meta_map.get(doc_id)

    class _FakePassageRepo:
        def __init__(self, _session) -> None:
            pass

        def list_by_document_with_provenance(self, doc_id: uuid.UUID):
            return list(passages_by_doc.get(doc_id, []))

    monkeypatch.setattr("app.generation.compare_service.DocumentRepository", _FakeDocRepo)
    monkeypatch.setattr("app.generation.compare_service.DocumentMetadataRepository", _FakeMetaRepo)
    monkeypatch.setattr("app.generation.compare_service.PassageRepository", _FakePassageRepo)


def _settings(**overrides) -> Settings:
    clear_settings_cache()
    base = {
        "GROQ_API_KEY": "gsk_test_dummy_key",
        "GROQ_MODEL": "openai/gpt-oss-120b",
        "GROQ_TPM_LIMIT": 8000,
        "GROQ_SAFETY_MARGIN_TOKENS": 600,
        "GROQ_MAX_TOKENS": 1536,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def test_catalog_endpoint_pagination_and_filtering(monkeypatch) -> None:
    doc1 = _make_doc(
        filename="DLHC01_2024_ARB.pdf",
        court="High Court of Delhi",
        year=2024,
        case_number="ARB.P. 11/2024",
        case_title="Alpha Traders v. Metro Infra",
        page_count=12,
    )
    doc2 = _make_doc(
        filename="HCMA01_2025_COMM.pdf",
        court="Madras High Court",
        year=2025,
        case_number="C.S.(COMM.DIV.) 22/2025",
        case_title="Southern Ports v. Coastal Logistics",
        page_count=8,
    )
    all_rows = [(doc1, 5), (doc2, 3)]
    captured_calls: list[dict[str, object]] = []

    class _FakeCatalogRepo:
        def __init__(self, _session) -> None:
            pass

        def list_catalog_documents(self, *, court=None, year=None, search=None, limit=50, offset=0):
            captured_calls.append(
                {"court": court, "year": year, "search": search, "limit": limit, "offset": offset}
            )
            filtered = all_rows
            if court:
                filtered = [r for r in filtered if (r[0].court_name or "").lower() == court.lower()]
            if year is not None:
                filtered = [r for r in filtered if r[0].year == year]
            if search:
                q = search.lower()
                filtered = [
                    r
                    for r in filtered
                    if q in r[0].original_filename.lower()
                    or q in (r[0].case_title or "").lower()
                    or q in (r[0].case_number or "").lower()
                ]
            return (filtered[offset : offset + limit], len(filtered))

    monkeypatch.setattr("app.api.v1.documents.DocumentRepository", _FakeCatalogRepo)
    app = create_app()
    app.dependency_overrides[get_db_session_factory] = lambda: _StubSessionFactory()
    client = TestClient(app)

    resp = client.get(
        "/api/v1/documents",
        params={"limit": 1, "offset": 0, "court": "Madras High Court", "year": 2025, "search": "Coastal"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["limit"] == 1
    assert body["offset"] == 0
    assert len(body["documents"]) == 1
    item = body["documents"][0]
    assert item["document_id"] == str(doc2.id)
    assert item["original_filename"] == "HCMA01_2025_COMM.pdf"
    assert item["court_name"] == "Madras High Court"
    assert item["passage_count"] == 3
    assert item["document_type"] == "unknown"
    assert item["commercial_status"] == "candidate"
    assert captured_calls[0]["search"] == "Coastal"
    assert _escape_like_pattern(r"50%_case\1") == r"50\%\_case\\1"


def test_identical_document_rejection_api_and_service(monkeypatch) -> None:
    doc = _make_doc(filename="A.pdf")
    _patch_repos(monkeypatch, docs={doc.id: doc}, passages_by_doc={})

    service = DocumentComparisonService(
        settings=_settings(),
        session_factory=_StubSessionFactory(),  # type: ignore[arg-type]
    )
    try:
        service.compare_documents(document_a_id=doc.id, document_b_id=doc.id)
        raise AssertionError("Expected IdenticalDocumentsError")
    except IdenticalDocumentsError:
        pass

    app = create_app()
    app.dependency_overrides[get_document_comparison_service] = lambda: service
    client = TestClient(app)
    resp = client.post(
        "/api/v1/documents/compare",
        json={"document_a_id": str(doc.id), "document_b_id": str(doc.id)},
    )
    assert resp.status_code == 400


def test_missing_document_returns_404(monkeypatch) -> None:
    doc_a = _make_doc(filename="A.pdf")
    missing_b = uuid.uuid4()
    _patch_repos(monkeypatch, docs={doc_a.id: doc_a}, passages_by_doc={})

    service = DocumentComparisonService(
        settings=_settings(),
        session_factory=_StubSessionFactory(),  # type: ignore[arg-type]
    )
    try:
        service.compare_documents(document_a_id=doc_a.id, document_b_id=missing_b)
        raise AssertionError("Expected ComparisonDocumentNotFoundError")
    except ComparisonDocumentNotFoundError:
        pass

    app = create_app()
    app.dependency_overrides[get_document_comparison_service] = lambda: service
    client = TestClient(app)
    resp = client.post(
        "/api/v1/documents/compare",
        json={"document_a_id": str(doc_a.id), "document_b_id": str(missing_b)},
    )
    assert resp.status_code == 404


def test_unusable_or_needs_ocr_skips_groq_invocation(monkeypatch) -> None:
    doc_a = _make_doc(filename="ScannedA.pdf", needs_ocr=True)
    doc_b = _make_doc(filename="NormalB.pdf", needs_ocr=False)
    p_b = _make_passage(
        passage_id=201,
        doc=doc_b,
        chunk_index=0,
        page_number=1,
        content="The petition is filed under Section 34 challenging the arbitral award dated 01.02.2024.",
    )
    _patch_repos(
        monkeypatch,
        docs={doc_a.id: doc_a, doc_b.id: doc_b},
        passages_by_doc={doc_a.id: [], doc_b.id: [p_b]},
    )

    groq_calls = 0

    def _fail_if_called(_settings):
        nonlocal groq_calls
        groq_calls += 1
        raise AssertionError("Groq should not be called when a document needs OCR.")

    service = DocumentComparisonService(
        settings=_settings(),
        session_factory=_StubSessionFactory(),  # type: ignore[arg-type]
        client_factory=_fail_if_called,
    )
    result = service.compare_documents(document_a_id=doc_a.id, document_b_id=doc_b.id)
    assert groq_calls == 0
    assert result.abstained is True
    assert result.document_a.coverage_mode == "unavailable"
    assert any("needs_ocr=True" in lim for lim in result.limitations)


def test_cross_document_isolation_and_full_document_budget_allocation(monkeypatch) -> None:
    doc_a = _make_doc(filename="ShortA.pdf", court="High Court of Delhi", year=2024)
    doc_b = _make_doc(filename="MediumB.pdf", court="Madras High Court", year=2025)
    doc_c = _make_doc(filename="UnrelatedC.pdf", court="Bombay High Court", year=2024)

    pa1 = _make_passage(
        passage_id=10,
        doc=doc_a,
        chunk_index=0,
        page_number=1,
        content="Judgment A holds that Section 34 review does not permit re-appreciation of evidence.",
    )
    pb1 = _make_passage(
        passage_id=20,
        doc=doc_b,
        chunk_index=0,
        page_number=1,
        content="Judgment B examines limitation under Section 34(3) and condonation of delay.",
    )
    pc1 = _make_passage(
        passage_id=30,
        doc=doc_c,
        chunk_index=0,
        page_number=1,
        content="Unrelated Judgment C passage that must never enter comparison context.",
    )
    _patch_repos(
        monkeypatch,
        docs={doc_a.id: doc_a, doc_b.id: doc_b, doc_c.id: doc_c},
        passages_by_doc={doc_a.id: [pa1], doc_b.id: [pb1], doc_c.id: [pc1]},
    )

    captured_messages: list[dict[str, str]] = []

    class _MockGroqClient:
        model_name = "openai/gpt-oss-120b"

        def generate_structured_output(self, messages, _schema):
            captured_messages.extend(messages)
            return LLMCompareRawResponse(
                court_reasoning_a=LLMDocumentTextBlock(
                    statement="Section 34 review excludes re-appreciation of evidence.",
                    status="grounded",
                    citations=[
                        LLMCitationCandidate(
                            citation_id="A1",
                            page_numbers=[1],
                            supporting_excerpt="Section 34 review does not permit re-appreciation of evidence.",
                        )
                    ],
                ),
                court_reasoning_b=LLMDocumentTextBlock(
                    statement="Court examined limitation under Section 34(3).",
                    status="grounded",
                    citations=[
                        LLMCitationCandidate(
                            citation_id="B1",
                            page_numbers=[1],
                            supporting_excerpt="Judgment B examines limitation under Section 34(3) and condonation of delay.",
                        )
                    ],
                ),
                similarities=[
                    LLMSimilarityItem(
                        point="Both judgments consider petitions arising under Section 34.",
                        citations_a=[
                            LLMCitationCandidate(
                                citation_id="A1",
                                page_numbers=[1],
                                supporting_excerpt="Section 34 review does not permit re-appreciation of evidence.",
                            )
                        ],
                        citations_b=[
                            LLMCitationCandidate(
                                citation_id="B1",
                                page_numbers=[1],
                                supporting_excerpt="Judgment B examines limitation under Section 34(3) and condonation of delay.",
                            )
                        ],
                    )
                ],
                overall_comparison=LLMOverallComparisonBlock(
                    summary="Both concern Section 34 issues with distinct reasoning focus.",
                    citations=[
                        LLMCitationCandidate(
                            citation_id="A1",
                            page_numbers=[1],
                            supporting_excerpt="Section 34 review does not permit re-appreciation of evidence.",
                        )
                    ],
                ),
                confidence="medium",
                abstained=False,
            )

    service = DocumentComparisonService(
        settings=_settings(),
        session_factory=_StubSessionFactory(),  # type: ignore[arg-type]
        client_factory=lambda _s: _MockGroqClient(),  # type: ignore[arg-type, return-value]
    )
    result = service.compare_documents(document_a_id=doc_a.id, document_b_id=doc_b.id)

    user_prompt = captured_messages[1]["content"]
    assert "Unrelated Judgment C" not in user_prompt
    assert "ShortA.pdf" in user_prompt
    assert "MediumB.pdf" in user_prompt
    assert result.abstained is False
    assert result.document_a.coverage_mode == "full_document"
    assert result.document_b.coverage_mode == "full_document"
    assert len(result.similarities) == 1
    assert result.court_reasoning.judgment_a.citations[0].document_id == doc_a.id
    assert result.court_reasoning.judgment_b.citations[0].document_id == doc_b.id


def test_long_document_sampled_preserves_open_close_focus_and_budget(monkeypatch) -> None:
    doc_a = _make_doc(filename="ShortDocA.pdf", page_count=1)
    doc_b = _make_doc(filename="LongDocB.pdf", page_count=30)

    pa0 = _make_passage(
        passage_id=100,
        doc=doc_a,
        chunk_index=0,
        page_number=1,
        content="Short A addresses breach of commercial contract and damages claim.",
    )
    long_chunk_body = " ".join(f"Clause {k} commercial submission paragraph." for k in range(45))
    passages_b = [
        _make_passage(
            passage_id=500 + idx,
            doc=doc_b,
            chunk_index=idx,
            page_number=idx + 1,
            content=(
                f"Passage {idx}: "
                + (
                    "arbitration indemnity counter-claim focus keyword match "
                    if idx == 4
                    else ""
                )
                + long_chunk_body
            ),
        )
        for idx in range(12)
    ]

    _patch_repos(
        monkeypatch,
        docs={doc_a.id: doc_a, doc_b.id: doc_b},
        passages_by_doc={doc_a.id: [pa0], doc_b.id: passages_b},
    )

    captured: list[list[dict[str, str]]] = []
    settings = _settings()

    class _MockGroqClient:
        model_name = "openai/gpt-oss-120b"

        def generate_structured_output(self, messages, _schema):
            captured.append(messages)
            return LLMCompareRawResponse(
                material_facts_a=LLMDocumentTextBlock(
                    statement="Breach of commercial contract claim.",
                    status="grounded",
                    citations=[
                        LLMCitationCandidate(
                            citation_id="A1",
                            page_numbers=[1],
                            supporting_excerpt="Short A addresses breach of commercial contract and damages claim.",
                        )
                    ],
                ),
                material_facts_b=LLMDocumentTextBlock(
                    statement="Opening passage context of LongDocB.",
                    status="grounded",
                    citations=[
                        LLMCitationCandidate(
                            citation_id="B1",
                            page_numbers=[1],
                            supporting_excerpt="Passage 0: Clause 0 commercial submission paragraph.",
                        )
                    ],
                ),
                confidence="low",
                abstained=False,
            )

    service = DocumentComparisonService(
        settings=settings,
        session_factory=_StubSessionFactory(),  # type: ignore[arg-type]
        client_factory=lambda _s: _MockGroqClient(),  # type: ignore[arg-type, return-value]
    )
    result = service.compare_documents(
        document_a_id=doc_a.id,
        document_b_id=doc_b.id,
        focus="arbitration indemnity counter-claim",
    )

    assert len(captured) == 1
    total_est = estimate_messages_tokens(captured[0]) + settings.resolved_groq_max_tokens
    assert total_est <= settings.resolved_groq_request_budget

    prompt_text = captured[0][1]["content"]
    # Opening (Passage 0), closing (Passage 11), and focus-matched Passage 4 must be included
    assert "Passage 0:" in prompt_text
    assert "Passage 11:" in prompt_text
    assert "Passage 4:" in prompt_text
    assert result.document_a.coverage_mode == "full_document"
    assert result.document_b.coverage_mode == "sampled"
    assert result.document_b.passages_supplied < result.document_b.total_passages
    assert any("Partial coverage for Judgment B" in lim for lim in result.limitations)


def test_sampled_without_focus_selects_evenly_spaced_chunks(monkeypatch) -> None:
    doc_a = _make_doc(filename="LongA.pdf", page_count=15)
    doc_b = _make_doc(filename="ShortB.pdf", page_count=1)
    filler = " ".join(f"Token{i}" for i in range(280))
    passages_a = [
        _make_passage(
            passage_id=1000 + idx,
            doc=doc_a,
            chunk_index=idx,
            page_number=idx + 1,
            content=f"SectionA_{idx}: {filler}",
        )
        for idx in range(10)
    ]
    pb0 = _make_passage(
        passage_id=2000,
        doc=doc_b,
        chunk_index=0,
        page_number=1,
        content="Short B procedural direction listing the matter on 12.04.2025.",
    )
    _patch_repos(
        monkeypatch,
        docs={doc_a.id: doc_a, doc_b.id: doc_b},
        passages_by_doc={doc_a.id: passages_a, doc_b.id: [pb0]},
    )

    captured_prompts: list[str] = []

    class _MockGroqClient:
        model_name = "openai/gpt-oss-120b"

        def generate_structured_output(self, messages, _schema):
            captured_prompts.append(messages[1]["content"])
            return LLMCompareRawResponse(
                case_details_a=LLMCaseDetailsBlock(
                    parties="Petitioner v Respondent",
                    procedural_posture="Commercial appeal",
                    status="grounded",
                    citations=[
                        LLMCitationCandidate(
                            citation_id="A1",
                            page_numbers=[1],
                            supporting_excerpt="SectionA_0: Token0 Token1",
                        )
                    ],
                ),
                case_details_b=LLMCaseDetailsBlock(
                    parties="Unknown",
                    procedural_posture="Procedural listing",
                    status="grounded",
                    citations=[
                        LLMCitationCandidate(
                            citation_id="B1",
                            page_numbers=[1],
                            supporting_excerpt="Short B procedural direction listing the matter on 12.04.2025.",
                        )
                    ],
                ),
                abstained=False,
            )

    service = DocumentComparisonService(
        settings=_settings(),
        session_factory=_StubSessionFactory(),  # type: ignore[arg-type]
        client_factory=lambda _s: _MockGroqClient(),  # type: ignore[arg-type, return-value]
    )
    result = service.compare_documents(document_a_id=doc_a.id, document_b_id=doc_b.id)
    assert "SectionA_0:" in captured_prompts[0]
    assert "SectionA_9:" in captured_prompts[0]
    assert result.document_a.coverage_mode == "sampled"


def test_comparison_citation_validation_ownership_excerpt_pages_and_sections() -> None:
    doc_a = _make_doc(filename="CaseA.pdf", court="High Court of Delhi", year=2024)
    doc_b = _make_doc(filename="CaseB.pdf", court="Madras High Court", year=2025)
    pa = _make_passage(
        passage_id=1,
        doc=doc_a,
        chunk_index=0,
        page_number=2,
        content="The arbitral tribunal committed patent illegality in ignoring Clause 8.",
    )
    pb = _make_passage(
        passage_id=2,
        doc=doc_b,
        chunk_index=0,
        page_number=5,
        content="Interest at 18 percent per annum was held excessive under Section 31(7).",
    )
    evidence_by_id = {
        "A1": EvidencePassage(
            evidence_id="A1",
            passage_id=pa.id,
            document_id=doc_a.id,
            original_filename=doc_a.original_filename,
            local_filename=doc_a.local_filename,
            court=doc_a.court_name,
            year=doc_a.year,
            bench=doc_a.aws_bench,
            document_type=doc_a.document_type.value,
            commercial_status=doc_a.commercial_status.value,
            physical_page_numbers=[2],
            passage_text=pa.content,
        ),
        "B1": EvidencePassage(
            evidence_id="B1",
            passage_id=pb.id,
            document_id=doc_b.id,
            original_filename=doc_b.original_filename,
            local_filename=doc_b.local_filename,
            court=doc_b.court_name,
            year=doc_b.year,
            bench=doc_b.aws_bench,
            document_type=doc_b.document_type.value,
            commercial_status=doc_b.commercial_status.value,
            physical_page_numbers=[5],
            passage_text=pb.content,
        ),
    }
    db_passages = {1: pa, 2: pb}

    raw = LLMCompareRawResponse(
        # 1. Cross-side hijacking: citing B1 inside Judgment A section -> must be rejected!
        material_facts_a=LLMDocumentTextBlock(
            statement="Claimed facts for A backed by B1 wrongly.",
            status="grounded",
            citations=[
                LLMCitationCandidate(
                    citation_id="B1",
                    page_numbers=[5],
                    supporting_excerpt="Interest at 18 percent per annum was held excessive",
                )
            ],
        ),
        # 2. Paraphrased excerpt -> must be rejected and section cleared to not_stated
        legal_issues_a=LLMDocumentPointsBlock(
            points=["Paraphrased issue about clause 8"],
            status="grounded",
            citations=[
                LLMCitationCandidate(
                    citation_id="A1",
                    page_numbers=[2],
                    supporting_excerpt="tribunal ignored clause 8 illegally",
                )
            ],
        ),
        # 3. Fabricated page number -> must be rejected
        parties_arguments_a=LLMDocumentTextBlock(
            statement="Argument attributed to page 99",
            status="grounded",
            citations=[
                LLMCitationCandidate(
                    citation_id="A1",
                    page_numbers=[99],
                    supporting_excerpt="committed patent illegality in ignoring Clause 8.",
                )
            ],
        ),
        # 4. Valid A and B reasoning
        court_reasoning_a=LLMDocumentTextBlock(
            statement="Court found patent illegality in ignoring Clause 8.",
            status="grounded",
            citations=[
                LLMCitationCandidate(
                    citation_id="A1",
                    page_numbers=[2],
                    supporting_excerpt="committed patent illegality in ignoring Clause 8.",
                )
            ],
        ),
        court_reasoning_b=LLMDocumentTextBlock(
            statement="Court found 18% interest excessive.",
            status="grounded",
            citations=[
                LLMCitationCandidate(
                    citation_id="B1",
                    page_numbers=[5],
                    supporting_excerpt="Interest at 18 percent per annum was held excessive",
                )
            ],
        ),
        # 5. Similarity missing valid B citation -> must be removed!
        similarities=[
            LLMSimilarityItem(
                point="Unsupported similarity citing only A.",
                citations_a=[
                    LLMCitationCandidate(
                        citation_id="A1",
                        page_numbers=[2],
                        supporting_excerpt="committed patent illegality in ignoring Clause 8.",
                    )
                ],
                citations_b=[],
            ),
            LLMSimilarityItem(
                point="Valid similarity citing both A and B.",
                citations_a=[
                    LLMCitationCandidate(
                        citation_id="A1",
                        page_numbers=[2],
                        supporting_excerpt="committed patent illegality in ignoring Clause 8.",
                    )
                ],
                citations_b=[
                    LLMCitationCandidate(
                        citation_id="B1",
                        page_numbers=[5],
                        supporting_excerpt="Interest at 18 percent per annum was held excessive",
                    )
                ],
            ),
        ],
        # 6. Difference citing only B cleanly kept; difference with failing A citation removed
        differences=[
            LLMDifferenceItem(
                dimension="Interest rate",
                point="Judgment B addresses 18% interest; not stated in supplied Judgment A text.",
                citations_a=[],
                citations_b=[
                    LLMCitationCandidate(
                        citation_id="B1",
                        page_numbers=[5],
                        supporting_excerpt="Interest at 18 percent per annum was held excessive",
                    )
                ],
            ),
            LLMDifferenceItem(
                dimension="Broken diff",
                point="Claimed difference with fabricated quote for A.",
                citations_a=[
                    LLMCitationCandidate(
                        citation_id="A1",
                        page_numbers=[2],
                        supporting_excerpt="nonexistent fabricated substring",
                    )
                ],
                citations_b=[],
            ),
        ],
        overall_comparison=LLMOverallComparisonBlock(
            summary="Both judgments address arbitral award challenges on distinct grounds.",
            citations=[
                LLMCitationCandidate(
                    citation_id="A1",
                    page_numbers=[2],
                    supporting_excerpt="committed patent illegality in ignoring Clause 8.",
                ),
                LLMCitationCandidate(
                    citation_id="B1",
                    page_numbers=[5],
                    supporting_excerpt="Interest at 18 percent per annum was held excessive",
                ),
            ],
        ),
        confidence="medium",
    )

    validated = validate_and_ground_comparison(
        raw=raw,
        document_a_id=doc_a.id,
        document_b_id=doc_b.id,
        evidence_by_id=evidence_by_id,
        db_passages_by_id=db_passages,
        case_details_summary="Case A vs Case B",
    )

    assert validated.abstained is False
    # Unsupported / cross-cited / paraphrased / wrong-page sections cleared to not_stated
    assert validated.material_facts.judgment_a.status == "not_stated"
    assert validated.material_facts.judgment_a.statement == ""
    assert validated.legal_issues.judgment_a.status == "not_stated"
    assert validated.legal_issues.judgment_a.points == []
    assert validated.parties_arguments.judgment_a.status == "not_stated"
    # Valid sections retained with PostgreSQL provenance
    assert validated.court_reasoning.judgment_a.status == "grounded"
    assert validated.court_reasoning.judgment_a.citations[0].physical_page_numbers == [2]
    assert validated.court_reasoning.judgment_b.citations[0].physical_page_numbers == [5]
    # Only dual-cited similarity kept
    assert len(validated.similarities) == 1
    assert validated.similarities[0].point == "Valid similarity citing both A and B."
    # Only grounded difference kept
    assert len(validated.differences) == 1
    assert validated.differences[0].dimension == "Interest rate"


def test_abstains_when_valid_evidence_missing_for_one_judgment() -> None:
    doc_a = _make_doc(filename="CaseA.pdf")
    doc_b = _make_doc(filename="CaseB.pdf")
    pa = _make_passage(
        passage_id=1,
        doc=doc_a,
        chunk_index=0,
        page_number=1,
        content="Judgment A dismissed the Section 34 challenge on limitation grounds.",
    )
    pb = _make_passage(
        passage_id=2,
        doc=doc_b,
        chunk_index=0,
        page_number=1,
        content="Matter adjourned to next Friday for appearance of counsel.",
    )
    evidence_by_id = {
        "A1": EvidencePassage(
            evidence_id="A1",
            passage_id=pa.id,
            document_id=doc_a.id,
            original_filename=doc_a.original_filename,
            local_filename=doc_a.local_filename,
            court=doc_a.court_name,
            year=doc_a.year,
            bench=doc_a.aws_bench,
            document_type=doc_a.document_type.value,
            commercial_status=doc_a.commercial_status.value,
            physical_page_numbers=[1],
            passage_text=pa.content,
        ),
        "B1": EvidencePassage(
            evidence_id="B1",
            passage_id=pb.id,
            document_id=doc_b.id,
            original_filename=doc_b.original_filename,
            local_filename=doc_b.local_filename,
            court=doc_b.court_name,
            year=doc_b.year,
            bench=doc_b.aws_bench,
            document_type=doc_b.document_type.value,
            commercial_status=doc_b.commercial_status.value,
            physical_page_numbers=[1],
            passage_text=pb.content,
        ),
    }

    # All Judgment B citations fail exact substring check -> cannot establish evidence for both docs
    raw = LLMCompareRawResponse(
        decision_and_outcome_a=LLMDocumentTextBlock(
            statement="Section 34 challenge dismissed.",
            status="grounded",
            citations=[
                LLMCitationCandidate(
                    citation_id="A1",
                    page_numbers=[1],
                    supporting_excerpt="dismissed the Section 34 challenge on limitation grounds.",
                )
            ],
        ),
        decision_and_outcome_b=LLMDocumentTextBlock(
            statement="Invented outcome for B.",
            status="grounded",
            citations=[
                LLMCitationCandidate(
                    citation_id="B1",
                    page_numbers=[1],
                    supporting_excerpt="Judgment B awarded damages of ten crores",
                )
            ],
        ),
        abstained=False,
    )

    validated = validate_and_ground_comparison(
        raw=raw,
        document_a_id=doc_a.id,
        document_b_id=doc_b.id,
        evidence_by_id=evidence_by_id,
        db_passages_by_id={1: pa, 2: pb},
        case_details_summary="Case A vs Case B",
    )

    assert validated.abstained is True
    assert validated.confidence == "low"
    assert any("Judgment B" in lim for lim in validated.limitations)
    # Verified Judgment A findings must be preserved with original PostgreSQL citations
    assert validated.decision_and_outcome.judgment_a.status == "grounded"
    assert validated.decision_and_outcome.judgment_a.statement == "Section 34 challenge dismissed."
    assert validated.decision_and_outcome.judgment_a.citations[0].document_id == doc_a.id
    assert validated.decision_and_outcome.judgment_a.citations[0].physical_page_numbers == [1]
    assert validated.decision_and_outcome.judgment_b.status == "not_stated"
    assert validated.similarities == []
    assert validated.differences == []


def test_partial_abstention_withholds_cross_judgment_differences_and_preserves_a() -> None:
    doc_a = _make_doc(filename="VerifiedA.pdf")
    doc_b = _make_doc(filename="UnverifiedB.pdf")
    pa = _make_passage(
        passage_id=11,
        doc=doc_a,
        chunk_index=0,
        page_number=3,
        content="Unconditional bank guarantees may be restrained only on egregious fraud.",
    )
    pb = _make_passage(
        passage_id=22,
        doc=doc_b,
        chunk_index=0,
        page_number=2,
        content="Appeals disposed of by consent appointing an Arbitral Tribunal.",
    )
    evidence_by_id = {
        "A1": EvidencePassage(
            evidence_id="A1",
            passage_id=pa.id,
            document_id=doc_a.id,
            original_filename=doc_a.original_filename,
            local_filename=doc_a.local_filename,
            court=doc_a.court_name,
            year=doc_a.year,
            bench=doc_a.aws_bench,
            document_type=doc_a.document_type.value,
            commercial_status=doc_a.commercial_status.value,
            physical_page_numbers=[3],
            passage_text=pa.content,
        ),
        "B1": EvidencePassage(
            evidence_id="B1",
            passage_id=pb.id,
            document_id=doc_b.id,
            original_filename=doc_b.original_filename,
            local_filename=doc_b.local_filename,
            court=doc_b.court_name,
            year=doc_b.year,
            bench=doc_b.aws_bench,
            document_type=doc_b.document_type.value,
            commercial_status=doc_b.commercial_status.value,
            physical_page_numbers=[2],
            passage_text=pb.content,
        ),
    }

    raw = LLMCompareRawResponse(
        court_reasoning_a=LLMDocumentTextBlock(
            statement="Injunction requires egregious fraud.",
            status="grounded",
            citations=[
                LLMCitationCandidate(
                    citation_id="A1",
                    page_numbers=[3],
                    supporting_excerpt="Unconditional bank guarantees may be restrained only on egregious fraud.",
                )
            ],
        ),
        court_reasoning_b=LLMDocumentTextBlock(
            statement="Disposed on page 99.",
            status="grounded",
            citations=[
                LLMCitationCandidate(
                    citation_id="B1",
                    page_numbers=[99],
                    supporting_excerpt="Appeals disposed of by consent",
                )
            ],
        ),
        similarities=[
            LLMSimilarityItem(
                point="Invalid similarity.",
                citations_a=[
                    LLMCitationCandidate(
                        citation_id="A1",
                        page_numbers=[3],
                        supporting_excerpt="Unconditional bank guarantees may be restrained only on egregious fraud.",
                    )
                ],
                citations_b=[],
            )
        ],
        differences=[
            LLMDifferenceItem(
                dimension="Merits vs consent",
                point="Difference claiming A without valid B.",
                citations_a=[
                    LLMCitationCandidate(
                        citation_id="A1",
                        page_numbers=[3],
                        supporting_excerpt="Unconditional bank guarantees may be restrained only on egregious fraud.",
                    )
                ],
                citations_b=[],
            )
        ],
        abstained=False,
    )

    validated = validate_and_ground_comparison(
        raw=raw,
        document_a_id=doc_a.id,
        document_b_id=doc_b.id,
        evidence_by_id=evidence_by_id,
        db_passages_by_id={11: pa, 22: pb},
        case_details_summary="VerifiedA vs UnverifiedB",
    )

    assert validated.abstained is True
    assert validated.court_reasoning.judgment_a.status == "grounded"
    assert validated.court_reasoning.judgment_b.status == "not_stated"
    assert validated.similarities == []
    assert validated.differences == []
    assert "Judgment B" in validated.overall_comparison.summary


def test_full_abstention_when_neither_side_has_verified_citations() -> None:
    doc_a = _make_doc(filename="BadA.pdf")
    doc_b = _make_doc(filename="BadB.pdf")
    pa = _make_passage(passage_id=1, doc=doc_a, chunk_index=0, page_number=1, content="Order adjourned.")
    pb = _make_passage(passage_id=2, doc=doc_b, chunk_index=0, page_number=1, content="Listed next week.")
    evidence_by_id = {
        "A1": EvidencePassage(
            evidence_id="A1",
            passage_id=1,
            document_id=doc_a.id,
            original_filename=doc_a.original_filename,
            local_filename=doc_a.local_filename,
            court=doc_a.court_name,
            year=doc_a.year,
            bench=doc_a.aws_bench,
            document_type=doc_a.document_type.value,
            commercial_status=doc_a.commercial_status.value,
            physical_page_numbers=[1],
            passage_text=pa.content,
        ),
        "B1": EvidencePassage(
            evidence_id="B1",
            passage_id=2,
            document_id=doc_b.id,
            original_filename=doc_b.original_filename,
            local_filename=doc_b.local_filename,
            court=doc_b.court_name,
            year=doc_b.year,
            bench=doc_b.aws_bench,
            document_type=doc_b.document_type.value,
            commercial_status=doc_b.commercial_status.value,
            physical_page_numbers=[1],
            passage_text=pb.content,
        ),
    }
    raw = LLMCompareRawResponse(
        case_details_a=LLMCaseDetailsBlock(
            parties="Fake A",
            status="grounded",
            citations=[LLMCitationCandidate(citation_id="A1", page_numbers=[1], supporting_excerpt="fabricated text")],
        ),
        case_details_b=LLMCaseDetailsBlock(
            parties="Fake B",
            status="grounded",
            citations=[LLMCitationCandidate(citation_id="B1", page_numbers=[5], supporting_excerpt="Listed next week.")],
        ),
    )

    validated = validate_and_ground_comparison(
        raw=raw,
        document_a_id=doc_a.id,
        document_b_id=doc_b.id,
        evidence_by_id=evidence_by_id,
        db_passages_by_id={1: pa, 2: pb},
        case_details_summary="BadA vs BadB",
    )

    assert validated.abstained is True
    assert validated.case_details.judgment_a.status == "not_stated"
    assert validated.case_details.judgment_b.status == "not_stated"
    assert "Judgment A and Judgment B" in validated.overall_comparison.summary


def test_comparison_completion_budget_and_truncation_guard() -> None:
    clear_settings_cache()
    settings = Settings(
        groq_api_key="gsk_test",
        groq_tpm_limit=8000,
        groq_safety_margin_tokens=600,
    )
    assert settings.resolved_groq_request_budget == 7400
    assert settings.resolved_groq_max_tokens == 1536
    assert settings.resolved_groq_compare_max_tokens == 2700

    # When TPM budget is tighter, compare reserve clamps safely below request budget
    tight = Settings(groq_tpm_limit=4200, groq_safety_margin_tokens=200)
    assert tight.resolved_groq_compare_max_tokens <= tight.resolved_groq_request_budget - 2000

    class _TruncatedMsg:
        content = '{"case_details_a":{"parties":"Incomplete"'

    class _TruncatedChoice:
        finish_reason = "length"
        message = _TruncatedMsg()

    class _TruncatedCompletion:
        choices = [_TruncatedChoice()]

    client = GroqAnswerClient(
        api_key="gsk_test",
        model_name="openai/gpt-oss-120b",
        temperature=0.1,
        max_tokens=1536,
    )
    client._client = type(
        "_FakeClient",
        (),
        {
            "chat": type(
                "_FakeChat",
                (),
                {
                    "completions": type(
                        "_FakeCompletions",
                        (),
                        {"create": staticmethod(lambda **_kw: _TruncatedCompletion())},
                    )()
                },
            )()
        },
    )()

    import pytest

    with pytest.raises(MalformedModelOutputError, match="finish_reason='length'"):
        client.generate_structured_output(
            [{"role": "user", "content": "Compare"}],
            LLMCompareRawResponse,
            max_tokens=2400,
        )


def test_prompt_uses_non_numeric_delimiters_and_explicit_page_metadata() -> None:
    doc_a = _make_doc(filename="DelimA.pdf")
    doc_b = _make_doc(filename="DelimB.pdf")
    ev_a = EvidencePassage(
        evidence_id="A1",
        passage_id=101,
        document_id=doc_a.id,
        original_filename=doc_a.original_filename,
        local_filename=doc_a.local_filename,
        court=doc_a.court_name,
        year=doc_a.year,
        bench=doc_a.aws_bench,
        document_type=doc_a.document_type.value,
        commercial_status=doc_a.commercial_status.value,
        physical_page_numbers=[1, 2, 3],
        passage_text="Paragraph 1\n\nParagraph 2\n\nParagraph 3\n\nParagraph 4",
    )
    ev_b = EvidencePassage(
        evidence_id="B1",
        passage_id=202,
        document_id=doc_b.id,
        original_filename=doc_b.original_filename,
        local_filename=doc_b.local_filename,
        court=doc_b.court_name,
        year=doc_b.year,
        bench=doc_b.aws_bench,
        document_type=doc_b.document_type.value,
        commercial_status=doc_b.commercial_status.value,
        physical_page_numbers=[1, 2],
        passage_text="Respondent block\n\nPrayer block",
    )
    msgs = build_compare_messages(evidence_a=[ev_a], evidence_b=[ev_b])
    user_msg = msgs[1]["content"]
    assert "[TEXT] " in user_msg
    assert 'passage_id="101"' in user_msg
    assert 'pages="[1,2,3]"' in user_msg
    # Ensure ambiguous "1: ", "2: ", "3: " line labels are not emitted
    for n in range(1, 6):
        assert f"\n{n}: " not in user_msg
    block_standalone = format_compare_evidence_block(ev_a, include_doc_attrs=True)
    assert 'file="DelimA.pdf"' in block_standalone
    assert "[TEXT] " in block_standalone


def test_salience_ranking_redistribution_and_no_duplicates() -> None:
    doc_a = _make_doc(filename="SalientA.pdf")
    doc_b = _make_doc(filename="SalientB.pdf")
    p_boiler = _make_passage(
        passage_id=1,
        doc=doc_a,
        chunk_index=1,
        page_number=2,
        content="Digitally Signed Signature Not Verified For Appellant For Respondents Mezzanine Floor.",
    )
    p_reasoning = _make_passage(
        passage_id=2,
        doc=doc_a,
        chunk_index=2,
        page_number=3,
        content=(
            "Submissions: Counsel argued unconditional bank guarantees cannot be restrained absent "
            "egregious fraud or special equities under Section 17 and Section 37 of the Act, 1996. Appeal dismissed."
        ),
    )
    ranked = _rank_middle_indices([p_boiler, p_reasoning], focus=None)
    assert ranked[0] == 1

    # Redistribution gives spare global tokens to the other document without duplicates
    pa_list = [
        _make_passage(passage_id=10 + i, doc=doc_a, chunk_index=i, page_number=i + 1, content=f"A chunk {i}")
        for i in range(4)
    ]
    pb_list = [
        _make_passage(passage_id=20 + i, doc=doc_b, chunk_index=i, page_number=i + 1, content=f"B chunk {i}")
        for i in range(5)
    ]
    idx_a, idx_b = _redistribute_unused_budget(
        idx_a=[0, 3],
        idx_b=[0, 4],
        passages_a=pa_list,
        passages_b=pb_list,
        costs_a=[500, 400, 400, 400],
        costs_b=[500, 400, 400, 400, 500],
        available_tokens=2700,
        focus=None,
    )
    # Used initially: 900 (A) + 1000 (B) = 1900; 800 remaining fits 1 chunk each -> 3 for A, 3 for B
    assert len(idx_a) == len(set(idx_a)) == 3
    assert len(idx_b) == len(set(idx_b)) == 3
