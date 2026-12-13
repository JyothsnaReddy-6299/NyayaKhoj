"""Phase 3.7 end-to-end API contract & error-handling integration tests (mocked Groq)."""

from __future__ import annotations

import uuid
from contextlib import nullcontext

from fastapi.testclient import TestClient

from app.api.deps import get_document_comparison_service, get_hybrid_retriever, get_qa_service
from app.api.v1.citations import treatment_to_schema
from app.core.config import Settings
from app.db.models.citation_treatment import CitationTreatment
from app.db.models.document import Document
from app.db.models.document_page import DocumentPage
from app.db.models.enums import (
    CommercialStatus,
    DocumentType,
    PageExtractionStatus,
    ProcessingStatus,
    TreatmentAnalysisStatus,
    TreatmentType,
)
from app.db.models.extracted_citation import ExtractedCitation
from app.db.models.passage import Passage
from app.db.models.passage_page_span import PassagePageSpan
from app.generation.compare_schemas import (
    LLMCaseDetailsBlock,
    LLMCompareRawResponse,
    LLMDifferenceItem,
    LLMSimilarityItem,
)
from app.generation.compare_service import DocumentComparisonService
from app.generation.exceptions import (
    GroqRateLimitError,
    GroqUpstreamError,
    MalformedModelOutputError,
)
from app.generation.qa_service import QAService
from app.generation.schemas import LLMCitationCandidate, LLMRawAnswer
from app.main import create_app
from app.retrieval.schemas import RetrievalResponseData, RetrievalResultItem


class _DummySession:
    def add(self, _obj) -> None:
        return None

    def flush(self) -> None:
        return None

    def commit(self) -> None:
        return None


class _DummySessionFactory:
    def __call__(self):
        return nullcontext(_DummySession())


def _sample_passage_and_item() -> tuple[Document, Passage, RetrievalResultItem]:
    doc = Document(
        id=uuid.uuid4(),
        original_filename="DLHC_TEST_2024.pdf",
        local_filename="2024_dhc_DLHC_TEST_2024.pdf",
        relative_path="judgments/selected_2024_2025/2024_dhc_DLHC_TEST_2024.pdf",
        sha256_hash="b" * 64,
        file_size_bytes=10240,
        page_count=5,
        court_name="High Court of Delhi",
        aws_bench="dhcdb",
        year=2024,
        document_type=DocumentType.UNKNOWN,
        commercial_status=CommercialStatus.CANDIDATE,
        processing_status=ProcessingStatus.CHUNKED,
        needs_ocr=False,
    )
    page = DocumentPage(
        id=uuid.uuid4(),
        document_id=doc.id,
        page_number=3,
        raw_text="Unconditional bank guarantees may be stayed only on egregious fraud.",
        clean_text="Unconditional bank guarantees may be stayed only on egregious fraud.",
        page_char_count=68,
        extraction_status=PageExtractionStatus.SUCCESS,
    )
    passage = Passage(
        id=401,
        document_id=doc.id,
        content=page.clean_text,
        content_hash="c" * 64,
        chunk_index=0,
        start_char=0,
        end_char=len(page.clean_text),
    )
    passage.document = doc
    span = PassagePageSpan(
        passage_id=passage.id,
        document_page_id=page.id,
        passage_start_char=0,
        passage_end_char=len(page.clean_text),
        page_start_char=0,
        page_end_char=len(page.clean_text),
    )
    span.document_page = page
    passage.page_spans = [span]

    item = RetrievalResultItem(
        passage_id=passage.id,
        passage_text=passage.content,
        document_id=doc.id,
        original_filename=doc.original_filename,
        local_filename=doc.local_filename,
        court=doc.court_name,
        year=doc.year,
        bench=doc.aws_bench,
        document_type=doc.document_type.value,
        commercial_status=doc.commercial_status.value,
        physical_page_numbers=[3],
        bm25_rank=1,
        bm25_score=4.2,
    )
    return doc, passage, item


def test_qa_api_empty_search_abstains_without_groq(monkeypatch) -> None:
    import app.generation.qa_service as qa_mod

    class _MockQARepo:
        def __init__(self, _session) -> None:
            pass

        def get_or_create_session(self, *, session_id=None, title=None):
            return type("_Sess", (), {"id": session_id or uuid.uuid4()})()

        def record_turn(self, **_kw):
            return type("_Turn", (), {"id": uuid.uuid4()})()

    monkeypatch.setattr(qa_mod, "QARepository", _MockQARepo)
    app = create_app()
    groq_called = False

    class _EmptyRetriever:
        def search(self, *, query: str, mode: str, top_k: int, filters=None):
            return RetrievalResponseData(
                query=query,
                mode=mode,  # type: ignore[arg-type]
                top_k=top_k,
                timing_ms=2.1,
                index_metadata={},
                results=[],
                filters=filters,
            )

    class _NeverCalledGroq:
        model_name = "openai/gpt-oss-120b"
        max_tokens = 1536

        def generate_answer(self, _messages):
            nonlocal groq_called
            groq_called = True
            raise AssertionError("Groq should not be called on empty retrieval")

    qa_svc = QAService(
        settings=Settings(_env_file=None, groq_api_key="gsk_test"),
        session_factory=_DummySessionFactory(),  # type: ignore[arg-type]
        retriever=_EmptyRetriever(),  # type: ignore[arg-type]
        groq_client_factory=lambda _s: _NeverCalledGroq(),  # type: ignore[arg-type, return-value]
    )
    app.dependency_overrides[get_qa_service] = lambda: qa_svc

    client = TestClient(app)
    resp = client.post(
        "/api/v1/qa",
        json={"question": "What does Kesavananda say about GST?", "retrieval_mode": "bm25", "top_k": 3},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert groq_called is False
    assert body["abstained"] is True
    assert body["passages_supplied"] == 0
    assert body["citations"] == []


def test_qa_api_strips_fabricated_citation_and_handles_upstream_errors(monkeypatch) -> None:
    import app.generation.qa_service as qa_mod

    _doc, passage, item = _sample_passage_and_item()

    class _MockPassageRepo:
        def __init__(self, _session) -> None:
            pass

        def get_by_ids_with_provenance(self, _ids):
            return {passage.id: passage}

    class _MockQARepo:
        def __init__(self, _session) -> None:
            pass

        def get_or_create_session(self, *, session_id=None, title=None):
            return type("_Sess", (), {"id": session_id or uuid.uuid4()})()

        def record_turn(self, **_kw):
            return type("_Turn", (), {"id": uuid.uuid4()})()

    monkeypatch.setattr(qa_mod, "PassageRepository", _MockPassageRepo)
    monkeypatch.setattr(qa_mod, "QARepository", _MockQARepo)

    class _OneHitRetriever:
        def search(self, *, query: str, mode: str, top_k: int, filters=None):
            return RetrievalResponseData(
                query=query,
                mode=mode,  # type: ignore[arg-type]
                top_k=top_k,
                timing_ms=3.0,
                index_metadata={},
                results=[item],
                filters=filters,
            )

    class _FabricatingGroq:
        model_name = "openai/gpt-oss-120b"
        max_tokens = 1536

        def generate_answer(self, _messages):
            return LLMRawAnswer(
                answer="Claim with non-matching quote.",
                key_points=[],
                reasoning_summary="Unsupported.",
                citations=[
                    LLMCitationCandidate(
                        citation_id="E1",
                        page_numbers=[3],
                        supporting_excerpt="totally invented sentence not in passage",
                    )
                ],
                limitations=[],
                confidence="high",
                abstained=False,
            )

    app = create_app()
    qa_svc = QAService(
        settings=Settings(_env_file=None, groq_api_key="gsk_test"),
        session_factory=_DummySessionFactory(),  # type: ignore[arg-type]
        retriever=_OneHitRetriever(),  # type: ignore[arg-type]
        groq_client_factory=lambda _s: _FabricatingGroq(),  # type: ignore[arg-type, return-value]
    )
    app.dependency_overrides[get_qa_service] = lambda: qa_svc

    client = TestClient(app)
    resp = client.post(
        "/api/v1/qa",
        json={"question": "When are bank guarantees stayed?", "retrieval_mode": "bm25", "top_k": 3},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["abstained"] is True
    assert body["citations"] == []

    # Timeout / upstream failure returns 502; rate limit returns 429
    class _TimeoutGroq:
        model_name = "openai/gpt-oss-120b"
        max_tokens = 1536

        def generate_answer(self, _messages):
            raise GroqUpstreamError("Groq network/timeout error: timed out")

    qa_timeout_svc = QAService(
        settings=Settings(_env_file=None, groq_api_key="gsk_test"),
        session_factory=_DummySessionFactory(),  # type: ignore[arg-type]
        retriever=_OneHitRetriever(),  # type: ignore[arg-type]
        groq_client_factory=lambda _s: _TimeoutGroq(),  # type: ignore[arg-type, return-value]
    )
    app.dependency_overrides[get_qa_service] = lambda: qa_timeout_svc
    err_resp = client.post(
        "/api/v1/qa",
        json={"question": "When are bank guarantees stayed?", "retrieval_mode": "bm25", "top_k": 3},
    )
    assert err_resp.status_code == 502


def test_compare_api_error_mapping_and_partial_verification(monkeypatch) -> None:
    import app.generation.compare_service as cmp_mod

    doc_a, pass_a, _ = _sample_passage_and_item()
    doc_b = Document(
        id=uuid.uuid4(),
        original_filename="HCMA_TEST_2024.pdf",
        local_filename="2024_hcma_HCMA_TEST_2024.pdf",
        relative_path="judgments/selected_2024_2025/2024_hcma_HCMA_TEST_2024.pdf",
        sha256_hash="d" * 64,
        file_size_bytes=10240,
        page_count=4,
        court_name="Madras High Court",
        aws_bench="mhcdb",
        year=2024,
        document_type=DocumentType.UNKNOWN,
        commercial_status=CommercialStatus.CANDIDATE,
        processing_status=ProcessingStatus.CHUNKED,
        needs_ocr=False,
    )
    page_b = DocumentPage(
        id=uuid.uuid4(),
        document_id=doc_b.id,
        page_number=2,
        raw_text="Appeals disposed of by consent appointing an Arbitral Tribunal.",
        clean_text="Appeals disposed of by consent appointing an Arbitral Tribunal.",
        page_char_count=63,
        extraction_status=PageExtractionStatus.SUCCESS,
    )
    pass_b = Passage(
        id=402,
        document_id=doc_b.id,
        content=page_b.clean_text,
        content_hash="e" * 64,
        chunk_index=0,
        start_char=0,
        end_char=len(page_b.clean_text),
    )
    pass_b.document = doc_b
    span_b = PassagePageSpan(
        passage_id=pass_b.id,
        document_page_id=page_b.id,
        passage_start_char=0,
        passage_end_char=len(page_b.clean_text),
        page_start_char=0,
        page_end_char=len(page_b.clean_text),
    )
    span_b.document_page = page_b
    pass_b.page_spans = [span_b]

    class _DocRepo:
        def __init__(self, _s) -> None:
            pass

        def get_by_id(self, did):
            return {doc_a.id: doc_a, doc_b.id: doc_b}.get(did)

    class _MetaRepo:
        def __init__(self, _s) -> None:
            pass

        def get_current_for_document(self, _did):
            return None

    class _PassRepo:
        def __init__(self, _s) -> None:
            pass

        def list_by_document_with_provenance(self, did):
            return {doc_a.id: [pass_a], doc_b.id: [pass_b]}.get(did, [])

    monkeypatch.setattr(cmp_mod, "DocumentRepository", _DocRepo)
    monkeypatch.setattr(cmp_mod, "DocumentMetadataRepository", _MetaRepo)
    monkeypatch.setattr(cmp_mod, "PassageRepository", _PassRepo)

    # 1. Partial verification preserves A while withholding similarities/differences
    class _PartialCompareGroq:
        model_name = "openai/gpt-oss-120b"

        def generate_structured_output(self, _messages, _schema):
            return LLMCompareRawResponse(
                case_details_a=LLMCaseDetailsBlock(
                    parties="Appellant vs Bank",
                    procedural_posture="Section 37 appeal",
                    status="grounded",
                    citations=[
                        LLMCitationCandidate(
                            citation_id="A1",
                            page_numbers=[3],
                            supporting_excerpt="Unconditional bank guarantees may be stayed only on egregious fraud.",
                        )
                    ],
                ),
                case_details_b=LLMCaseDetailsBlock(
                    parties="Bad B",
                    status="grounded",
                    citations=[
                        LLMCitationCandidate(
                            citation_id="B1",
                            page_numbers=[2],
                            supporting_excerpt="fabricated excerpt",
                        )
                    ],
                ),
                similarities=[
                    LLMSimilarityItem(
                        point="Should be removed",
                        citations_a=[
                            LLMCitationCandidate(
                                citation_id="A1",
                                page_numbers=[3],
                                supporting_excerpt="Unconditional bank guarantees may be stayed only on egregious fraud.",
                            )
                        ],
                        citations_b=[],
                    )
                ],
                differences=[
                    LLMDifferenceItem(
                        dimension="Relief",
                        point="Should be removed without B evidence",
                        citations_a=[
                            LLMCitationCandidate(
                                citation_id="A1",
                                page_numbers=[3],
                                supporting_excerpt="Unconditional bank guarantees may be stayed only on egregious fraud.",
                            )
                        ],
                        citations_b=[],
                    )
                ],
                abstained=False,
            )

    app = create_app()
    settings = Settings(_env_file=None, groq_api_key="gsk_test")
    app.dependency_overrides[get_document_comparison_service] = lambda: DocumentComparisonService(
        settings=settings,
        session_factory=_DummySessionFactory(),  # type: ignore[arg-type]
        client_factory=lambda _s: _PartialCompareGroq(),  # type: ignore[arg-type, return-value]
    )
    client = TestClient(app)

    ok_resp = client.post(
        "/api/v1/documents/compare",
        json={"document_a_id": str(doc_a.id), "document_b_id": str(doc_b.id)},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["abstained"] is True
    assert body["case_details"]["judgment_a"]["status"] == "grounded"
    assert body["case_details"]["judgment_b"]["status"] == "not_stated"
    assert body["similarities"] == []
    assert body["differences"] == []

    # 2. Malformed/truncated Groq response -> 502; rate limit -> 429
    class _MalformedGroq:
        model_name = "openai/gpt-oss-120b"

        def generate_structured_output(self, _messages, _schema):
            raise MalformedModelOutputError("Groq response was truncated before completion (finish_reason='length').")

    app.dependency_overrides[get_document_comparison_service] = lambda: DocumentComparisonService(
        settings=settings,
        session_factory=_DummySessionFactory(),  # type: ignore[arg-type]
        client_factory=lambda _s: _MalformedGroq(),  # type: ignore[arg-type, return-value]
    )
    bad_resp = client.post(
        "/api/v1/documents/compare",
        json={"document_a_id": str(doc_a.id), "document_b_id": str(doc_b.id)},
    )
    assert bad_resp.status_code == 502

    class _RateLimitGroq:
        model_name = "openai/gpt-oss-120b"

        def generate_structured_output(self, _messages, _schema):
            raise GroqRateLimitError("Rate limit reached")

    app.dependency_overrides[get_document_comparison_service] = lambda: DocumentComparisonService(
        settings=settings,
        session_factory=_DummySessionFactory(),  # type: ignore[arg-type]
        client_factory=lambda _s: _RateLimitGroq(),  # type: ignore[arg-type, return-value]
    )
    rl_resp = client.post(
        "/api/v1/documents/compare",
        json={"document_a_id": str(doc_a.id), "document_b_id": str(doc_b.id)},
    )
    assert rl_resp.status_code == 429


def test_treatment_to_schema_never_leaks_uncompleted_or_unverified_quote() -> None:
    doc_src = Document(
        id=uuid.uuid4(),
        original_filename="Src.pdf",
        local_filename="Src.pdf",
        relative_path="Src.pdf",
        sha256_hash="a" * 64,
        file_size_bytes=100,
    )
    doc_tgt = Document(
        id=uuid.uuid4(),
        original_filename="Tgt.pdf",
        local_filename="Tgt.pdf",
        relative_path="Tgt.pdf",
        sha256_hash="b" * 64,
        file_size_bytes=100,
    )
    cit = ExtractedCitation(
        id=uuid.uuid4(),
        source_document_id=doc_src.id,
        original_citation_text="2020 SCC 1",
        normalized_citation="2020_SCC_1",
        citation_type="SCC",
    )

    unverified = CitationTreatment(
        id=uuid.uuid4(),
        extracted_citation_id=cit.id,
        citation_edge_id=uuid.uuid4(),
        source_document_id=doc_src.id,
        target_document_id=doc_tgt.id,
        source_page_numbers=[2],
        treatment_type=TreatmentType.FOLLOWED,
        analysis_status=TreatmentAnalysisStatus.INSUFFICIENT_EVIDENCE,
        evidence_quotation="Should never be leaked",
        verification_passed=False,
    )
    unverified.source_document = doc_src
    unverified.target_document = doc_tgt
    unverified.extracted_citation = cit
    assert treatment_to_schema(unverified).evidence_quotation is None

    verified = CitationTreatment(
        id=uuid.uuid4(),
        extracted_citation_id=cit.id,
        citation_edge_id=uuid.uuid4(),
        source_document_id=doc_src.id,
        target_document_id=doc_tgt.id,
        source_page_numbers=[2],
        treatment_type=TreatmentType.FOLLOWED,
        analysis_status=TreatmentAnalysisStatus.COMPLETED,
        evidence_quotation="Verified quotation.",
        verification_passed=True,
    )
    verified.source_document = doc_src
    verified.target_document = doc_tgt
    verified.extracted_citation = cit
    assert treatment_to_schema(verified).evidence_quotation == "Verified quotation."


def test_search_empty_results_api() -> None:
    app = create_app()

    class _EmptySearchRetriever:
        def search(self, *, query: str, mode: str, top_k: int, filters=None):
            return RetrievalResponseData(
                query=query,
                mode=mode,  # type: ignore[arg-type]
                top_k=top_k,
                timing_ms=1.2,
                index_metadata={},
                results=[],
                filters=filters,
            )

    app.dependency_overrides[get_hybrid_retriever] = lambda: _EmptySearchRetriever()
    client = TestClient(app)
    resp = client.post("/api/v1/search", json={"query": "nonexistentterm", "mode": "bm25", "top_k": 5})
    assert resp.status_code == 200
    assert resp.json()["total_results"] == 0
    assert resp.json()["results"] == []
