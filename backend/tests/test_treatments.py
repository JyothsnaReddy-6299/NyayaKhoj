"""Focused tests for Phase 3.6A evidence-grounded judicial treatment analysis."""

from __future__ import annotations

import uuid
from contextlib import nullcontext
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_treatment_analysis_service
from app.api.v1.citations import get_citations_session_factory
from app.api.v1.documents import get_db_session_factory
from app.core.config import Settings
from app.db.models.citation_edge import CitationEdge
from app.db.models.citation_treatment import CitationTreatment
from app.db.models.document import Document
from app.db.models.document_page import DocumentPage
from app.db.models.enums import (
    CitationResolutionStatus,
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
from app.db.repositories.treatment_repository import summarize_edge_treatments
from app.generation.exceptions import GroqRateLimitError
from app.generation.treatment_analyzer import (
    TreatmentAnalysisService,
    build_treatment_messages,
    verify_treatment_candidate,
)
from app.generation.treatment_schemas import (
    TREATMENT_DISCLAIMER,
    LLMTreatmentCandidate,
)
from app.main import create_app


def _make_doc(
    *,
    filename: str,
    court: str = "High Court of Delhi",
    year: int = 2024,
    case_number: str = "O.M.P. (COMM)/100/2024",
    case_title: str = "Alpha Infra Ltd v. Beta Energy Corp",
) -> Document:
    return Document(
        id=uuid.uuid4(),
        original_filename=filename,
        local_filename=f"{year}_{filename}",
        relative_path=f"judgments/selected_2024_2025/{year}_{filename}",
        sha256_hash=uuid.uuid4().hex * 2,
        file_size_bytes=4096,
        page_count=10,
        court_name=court,
        aws_bench="dhcdb",
        year=year,
        case_type="O.M.P. (COMM)",
        case_number=case_number,
        case_title=case_title,
        document_type=DocumentType.UNKNOWN,
        commercial_status=CommercialStatus.CANDIDATE,
        processing_status=ProcessingStatus.CHUNKED,
        needs_ocr=False,
    )


def _make_passage(
    *,
    passage_id: int,
    doc: Document,
    content: str,
    page_number: int = 4,
    with_spans: bool = True,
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
        chunk_index=0,
        start_char=0,
        end_char=len(content),
    )
    passage.document = doc
    if with_spans:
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
    else:
        passage.page_spans = []
    return passage


def _make_resolved_citation(
    *,
    source_doc: Document,
    target_doc: Document,
    passage: Passage | None,
    original_text: str = "(2019) 10 SCC 1",
    normalized_citation: str = "(2019) 10 SCC 1",
    cited_case_title: str = "Gamma Builders v. Delta Corp",
    edge_id: uuid.UUID | None = None,
    char_start: int = 20,
    page_numbers: list[int] | None = None,
) -> ExtractedCitation:
    occ = ExtractedCitation(
        id=uuid.uuid4(),
        source_document_id=source_doc.id,
        target_document_id=target_doc.id,
        graph_edge_id=edge_id or uuid.uuid4(),
        source_passage_id=passage.id if passage is not None else None,
        original_citation_text=original_text,
        normalized_citation=normalized_citation,
        citation_type="scc",
        cited_case_title=cited_case_title,
        source_page_numbers=page_numbers or [4],
        context_excerpt=original_text,
        char_start=char_start,
        occurrence_hash=uuid.uuid4().hex * 2,
        resolution_status=CitationResolutionStatus.RESOLVED,
        resolution_method="reporter_citation",
        extraction_method="deterministic_parser_v1",
        confidence=0.95,
    )
    occ.source_document = source_doc
    occ.target_document = target_doc
    occ.source_passage = passage
    occ.treatment = None
    return occ


@pytest.mark.parametrize(
    ("treatment_enum", "sentence"),
    [
        (
            TreatmentType.FOLLOWED,
            "Respectfully following Gamma Builders v. Delta Corp, (2019) 10 SCC 1, we adopt the same rule.",
        ),
        (
            TreatmentType.APPLIED,
            "Applying the principle in Gamma Builders v. Delta Corp, (2019) 10 SCC 1 to these facts, the claim fails.",
        ),
        (
            TreatmentType.DISTINGUISHED,
            "The judgment in Gamma Builders v. Delta Corp, (2019) 10 SCC 1 is clearly distinguishable on facts.",
        ),
        (
            TreatmentType.DOUBTED,
            "With great respect, we entertain serious doubt about the correctness of Gamma Builders v. Delta Corp, (2019) 10 SCC 1.",
        ),
        (
            TreatmentType.QUESTIONED,
            "The broad reasoning in Gamma Builders v. Delta Corp, (2019) 10 SCC 1 was questioned in subsequent orders.",
        ),
        (
            TreatmentType.OVERRULED,
            "We hold that Gamma Builders v. Delta Corp, (2019) 10 SCC 1 stands expressly overruled and is no longer good law.",
        ),
        (
            TreatmentType.REVERSED,
            "The impugned order in Gamma Builders v. Delta Corp, (2019) 10 SCC 1 under appeal is hereby reversed.",
        ),
        (
            TreatmentType.AFFIRMED,
            "The view taken by the Single Judge in Gamma Builders v. Delta Corp, (2019) 10 SCC 1 is affirmed in this appeal.",
        ),
        (
            TreatmentType.REFERRED,
            "In view of conflicting opinions on Gamma Builders v. Delta Corp, (2019) 10 SCC 1, the issue is referred to a larger Bench.",
        ),
        (
            TreatmentType.CITED_WITHOUT_TREATMENT,
            "Counsel also cited Gamma Builders v. Delta Corp, (2019) 10 SCC 1 among other authorities.",
        ),
    ],
)
def test_verified_substantive_treatment_categories(
    treatment_enum: TreatmentType,
    sentence: str,
) -> None:
    """Synthetic passage verification confirms each supported substantive category when quote matches exactly."""
    citing_doc = _make_doc(filename="Later2025.pdf", year=2025)
    target_doc = _make_doc(
        filename="Earlier2019.pdf",
        court="Supreme Court of India",
        year=2019,
        case_title="Gamma Builders v. Delta Corp",
    )
    passage_text = f"14. Background submission.\n15. {sentence}\n16. Conclusion follows."
    passage = _make_passage(passage_id=101, doc=citing_doc, content=passage_text, page_number=7)
    occ = _make_resolved_citation(
        source_doc=citing_doc,
        target_doc=target_doc,
        passage=passage,
        char_start=passage_text.index("(2019)"),
        page_numbers=[7],
    )

    candidate = LLMTreatmentCandidate(
        target_document_id=str(target_doc.id),
        target_reference_match=True,
        treatment_type=treatment_enum,
        evidence_quotation=sentence,
        page_numbers=[7],
        confidence=0.92,
        rationale=f"Synthetic test for {treatment_enum.value}.",
    )
    result = verify_treatment_candidate(
        candidate=candidate,
        citation=occ,
        target_doc=target_doc,
        source_passage=passage,
    )

    assert result.verified is True
    assert result.treatment_type == treatment_enum
    assert result.analysis_status == TreatmentAnalysisStatus.COMPLETED
    assert result.evidence_quotation == sentence
    assert result.page_numbers == [7]
    assert result.rejection_reason is None


def test_unclear_classification_marks_insufficient_evidence() -> None:
    citing_doc = _make_doc(filename="Later.pdf", year=2025)
    target_doc = _make_doc(filename="Earlier.pdf", year=2019, case_title="Gamma Builders v. Delta Corp")
    text = "12. Reference to Gamma Builders v. Delta Corp, (2019) 10 SCC 1 without fuller text..."
    passage = _make_passage(passage_id=102, doc=citing_doc, content=text, page_number=3)
    occ = _make_resolved_citation(source_doc=citing_doc, target_doc=target_doc, passage=passage, page_numbers=[3])

    candidate = LLMTreatmentCandidate(
        target_document_id=str(target_doc.id),
        target_reference_match=True,
        treatment_type=TreatmentType.UNCLEAR,
        evidence_quotation=text,
        page_numbers=[3],
        confidence=0.35,
        rationale="Text ends abruptly before stating judicial treatment.",
    )
    result = verify_treatment_candidate(
        candidate=candidate,
        citation=occ,
        target_doc=target_doc,
        source_passage=passage,
    )
    assert result.verified is False
    assert result.treatment_type == TreatmentType.UNCLEAR
    assert result.analysis_status == TreatmentAnalysisStatus.INSUFFICIENT_EVIDENCE
    assert result.evidence_quotation == text


def test_exact_substring_with_newlines_verified_and_fabricated_or_paraphrased_rejected() -> None:
    citing_doc = _make_doc(filename="Later.pdf", year=2025)
    target_doc = _make_doc(filename="Earlier.pdf", year=2019, case_title="Gamma Builders v. Delta Corp")
    exact_quote = "Applying Gamma Builders v. Delta Corp, (2019) 10 SCC 1,\nwe reject the challenge."
    passage = _make_passage(
        passage_id=103,
        doc=citing_doc,
        content=f"Paragraph 9.\n{exact_quote}\nParagraph 10.",
        page_number=5,
    )
    occ = _make_resolved_citation(source_doc=citing_doc, target_doc=target_doc, passage=passage, page_numbers=[5])

    valid = verify_treatment_candidate(
        candidate=LLMTreatmentCandidate(
            target_document_id=str(target_doc.id),
            target_reference_match=True,
            treatment_type=TreatmentType.APPLIED,
            evidence_quotation=exact_quote,
            page_numbers=[5],
            confidence=0.9,
            rationale="Exact line-break substring.",
        ),
        citation=occ,
        target_doc=target_doc,
        source_passage=passage,
    )
    assert valid.verified is True

    # Unwrapped newline (paraphrased whitespace) must be rejected
    unwrapped_quote = exact_quote.replace("\n", " ")
    rejected_ws = verify_treatment_candidate(
        candidate=LLMTreatmentCandidate(
            target_document_id=str(target_doc.id),
            target_reference_match=True,
            treatment_type=TreatmentType.APPLIED,
            evidence_quotation=unwrapped_quote,
            page_numbers=[5],
            confidence=0.9,
            rationale="Whitespace altered.",
        ),
        citation=occ,
        target_doc=target_doc,
        source_passage=passage,
    )
    assert rejected_ws.verified is False
    assert rejected_ws.treatment_type == TreatmentType.UNCLEAR
    assert rejected_ws.analysis_status == TreatmentAnalysisStatus.INSUFFICIENT_EVIDENCE
    assert rejected_ws.evidence_quotation is None
    assert "not an exact substring" in (rejected_ws.rejection_reason or "")

    # Fabricated quotation or fabricated page must be rejected
    fabricated = verify_treatment_candidate(
        candidate=LLMTreatmentCandidate(
            target_document_id=str(target_doc.id),
            target_reference_match=True,
            treatment_type=TreatmentType.OVERRULED,
            evidence_quotation="We completely overrule every precedent cited by counsel.",
            page_numbers=[99],
            confidence=0.95,
            rationale="Fabricated.",
        ),
        citation=occ,
        target_doc=target_doc,
        source_passage=passage,
    )
    assert fabricated.verified is False
    assert fabricated.analysis_status == TreatmentAnalysisStatus.INSUFFICIENT_EVIDENCE
    assert fabricated.evidence_quotation is None


def test_incorrect_target_judgment_and_multi_case_misattribution_rejected() -> None:
    citing_doc = _make_doc(filename="Later.pdf", year=2025)
    target_gamma = _make_doc(
        filename="Gamma2019.pdf",
        year=2019,
        case_title="Gamma Builders v. Delta Corp",
    )
    other_omega = _make_doc(
        filename="Omega2021.pdf",
        year=2021,
        case_title="Omega Infra v. Zeta Steels",
    )
    multi_case_text = (
        "20. In Omega Infra v. Zeta Steels, (2021) 4 SCC 55, the rule was distinguished.\n"
        "21. Conversely, Gamma Builders v. Delta Corp, (2019) 10 SCC 1 applies squarely."
    )
    passage = _make_passage(passage_id=104, doc=citing_doc, content=multi_case_text, page_number=8)
    occ = _make_resolved_citation(
        source_doc=citing_doc,
        target_doc=target_gamma,
        passage=passage,
        char_start=multi_case_text.index("(2019)"),
        page_numbers=[8],
    )

    # 1. Wrong target_document_id echoed
    wrong_uuid = verify_treatment_candidate(
        candidate=LLMTreatmentCandidate(
            target_document_id=str(other_omega.id),
            target_reference_match=True,
            treatment_type=TreatmentType.DISTINGUISHED,
            evidence_quotation="Conversely, Gamma Builders v. Delta Corp, (2019) 10 SCC 1 applies squarely.",
            page_numbers=[8],
            confidence=0.8,
            rationale="Wrong UUID.",
        ),
        citation=occ,
        target_doc=target_gamma,
        source_passage=passage,
    )
    assert wrong_uuid.verified is False
    assert "Target document mismatch" in (wrong_uuid.rejection_reason or "")

    # 2. Quoting Omega Infra sentence while classifying Gamma Builders
    misattributed_quote = verify_treatment_candidate(
        candidate=LLMTreatmentCandidate(
            target_document_id=str(target_gamma.id),
            target_reference_match=True,
            treatment_type=TreatmentType.DISTINGUISHED,
            evidence_quotation="In Omega Infra v. Zeta Steels, (2021) 4 SCC 55, the rule was distinguished.",
            page_numbers=[8],
            confidence=0.85,
            rationale="Misattributed sentence.",
        ),
        citation=occ,
        target_doc=target_gamma,
        source_passage=passage,
    )
    assert misattributed_quote.verified is False
    assert misattributed_quote.analysis_status == TreatmentAnalysisStatus.INSUFFICIENT_EVIDENCE
    assert "different case/citation" in (misattributed_quote.rejection_reason or "")


def test_direction_preserved_and_reversed_or_self_citation_rejected() -> None:
    citing_doc = _make_doc(filename="Later.pdf", year=2025)
    target_doc = _make_doc(filename="Earlier.pdf", year=2019, case_title="Gamma Builders v. Delta Corp")
    text = "Followed Gamma Builders v. Delta Corp, (2019) 10 SCC 1 on limitation."
    passage = _make_passage(passage_id=105, doc=citing_doc, content=text, page_number=2)
    occ = _make_resolved_citation(source_doc=citing_doc, target_doc=target_doc, passage=passage, page_numbers=[2])

    # Prompt always puts citing -> target direction clearly
    msgs = build_treatment_messages(
        citation=occ,
        source_doc=citing_doc,
        target_doc=target_doc,
        passage=passage,
        db_pages=[2],
    )
    assert f"citing_source_document_id: {citing_doc.id}" in msgs[1]["content"]
    assert f"target_document_id: {target_doc.id}" in msgs[1]["content"]

    # Passing citing_doc instead of target_doc as target_doc triggers direction guard
    reversed_target = verify_treatment_candidate(
        candidate=LLMTreatmentCandidate(
            target_document_id=str(citing_doc.id),
            target_reference_match=True,
            treatment_type=TreatmentType.FOLLOWED,
            evidence_quotation=text,
            page_numbers=[2],
            confidence=0.9,
            rationale="Reversed.",
        ),
        citation=occ,
        target_doc=citing_doc,
        source_passage=passage,
    )
    assert reversed_target.verified is False
    assert reversed_target.analysis_status == TreatmentAnalysisStatus.INSUFFICIENT_EVIDENCE


def test_multiple_occurrences_preserve_distinct_contexts_without_collapsing() -> None:
    citing_doc = _make_doc(filename="Later.pdf", year=2025)
    target_doc = _make_doc(filename="Earlier.pdf", year=2019, case_title="Gamma Builders v. Delta Corp")
    edge = CitationEdge(
        id=uuid.uuid4(),
        source_document_id=citing_doc.id,
        target_document_id=target_doc.id,
        mention_count=2,
        normalized_citations=["(2019) 10 SCC 1"],
        source_page_numbers=[3, 12],
        resolution_method="reporter_citation",
        confidence=0.95,
    )
    occ1_id = uuid.uuid4()
    occ2_id = uuid.uuid4()

    t1 = CitationTreatment(
        id=uuid.uuid4(),
        extracted_citation_id=occ1_id,
        citation_edge_id=edge.id,
        source_document_id=citing_doc.id,
        target_document_id=target_doc.id,
        source_passage_id=201,
        source_page_numbers=[3],
        treatment_type=TreatmentType.FOLLOWED,
        analysis_status=TreatmentAnalysisStatus.COMPLETED,
        evidence_quotation="Respectfully following (2019) 10 SCC 1 on jurisdiction.",
        verification_passed=True,
    )
    t2 = CitationTreatment(
        id=uuid.uuid4(),
        extracted_citation_id=occ2_id,
        citation_edge_id=edge.id,
        source_document_id=citing_doc.id,
        target_document_id=target_doc.id,
        source_passage_id=202,
        source_page_numbers=[12],
        treatment_type=TreatmentType.DISTINGUISHED,
        analysis_status=TreatmentAnalysisStatus.COMPLETED,
        evidence_quotation="However, (2019) 10 SCC 1 is distinguishable regarding damages.",
        verification_passed=True,
    )

    summary = summarize_edge_treatments(
        edge=edge,
        occurrence_ids=[occ1_id, occ2_id],
        treatments=[t1, t2],
    )
    assert summary.total_resolved_occurrences == 2
    assert summary.verified_occurrence_count == 2
    assert summary.has_multiple_treatments is True
    assert summary.treatment_breakdown == {"FOLLOWED": 1, "DISTINGUISHED": 1}
    # Conflicting substantive treatments must NOT silently collapse to one label
    assert summary.dominant_treatment is None
    assert summary.analysis_coverage == "completed"


def test_duplicate_skip_partial_failure_resume_and_missing_provenance(monkeypatch) -> None:
    """Verify idempotent skip, no duplicate LLM calls, partial failure persistence, safe resumption, and missing provenance."""
    citing_doc = _make_doc(filename="Later2025.pdf", year=2025)
    target_doc = _make_doc(filename="Earlier2019.pdf", year=2019, case_title="Gamma Builders v. Delta Corp")

    q1 = "Applying Gamma Builders v. Delta Corp, (2019) 10 SCC 1 to issue 1."
    q2 = "Following Gamma Builders v. Delta Corp, (2019) 10 SCC 1 on issue 2."
    p1 = _make_passage(passage_id=301, doc=citing_doc, content=q1, page_number=4, with_spans=True)
    p2 = _make_passage(passage_id=302, doc=citing_doc, content=q2, page_number=9, with_spans=True)
    p_no_pages = _make_passage(passage_id=303, doc=citing_doc, content=q1, page_number=1, with_spans=False)

    edge_id = uuid.uuid4()
    occ1 = _make_resolved_citation(source_doc=citing_doc, target_doc=target_doc, passage=p1, edge_id=edge_id, page_numbers=[4])
    occ2 = _make_resolved_citation(source_doc=citing_doc, target_doc=target_doc, passage=p2, edge_id=edge_id, page_numbers=[9])
    occ_no_prov = _make_resolved_citation(
        source_doc=citing_doc,
        target_doc=target_doc,
        passage=p_no_pages,
        edge_id=edge_id,
        page_numbers=[],
    )

    records_by_occ: dict[uuid.UUID, CitationTreatment] = {}
    all_occurrences = [occ1, occ2, occ_no_prov]

    class _FakeTreatmentRepo:
        def __init__(self, _s) -> None:
            pass

        def load_resolved_citations(self, *, document_id=None, edge_id=None):
            rows = list(all_occurrences)
            if document_id is not None:
                rows = [r for r in rows if r.source_document_id == document_id or r.target_document_id == document_id]
            if edge_id is not None:
                rows = [r for r in rows if r.graph_edge_id == edge_id]
            for r in rows:
                r.treatment = records_by_occ.get(r.id)
            return rows

        def upsert_treatment(self, *, citation, **kwargs) -> CitationTreatment:
            existing = records_by_occ.get(citation.id)
            if existing is None:
                rec = CitationTreatment(
                    id=uuid.uuid4(),
                    extracted_citation_id=citation.id,
                    citation_edge_id=citation.graph_edge_id,
                    source_document_id=citation.source_document_id,
                    target_document_id=citation.target_document_id,
                    source_passage_id=citation.source_passage_id,
                    **kwargs,
                )
                records_by_occ[citation.id] = rec
            else:
                for k, v in kwargs.items():
                    setattr(existing, k, v)
                rec = existing
            citation.treatment = rec
            return rec

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def commit(self):
            pass

    call_log: list[str] = []
    should_rate_limit_second = True

    class _FakeGroqClient:
        model_name = "openai/gpt-oss-120b"
        max_tokens = 768

        def generate_structured_output(self, messages, _schema_cls):
            user_text = messages[1]["content"]
            call_log.append(user_text)
            if f'passage_id="{p1.id}"' in user_text:
                return LLMTreatmentCandidate(
                    target_document_id=str(target_doc.id),
                    target_reference_match=True,
                    treatment_type=TreatmentType.APPLIED,
                    evidence_quotation=q1,
                    page_numbers=[4],
                    confidence=0.91,
                    rationale="Applied in issue 1.",
                )
            if should_rate_limit_second:
                raise GroqRateLimitError("429 TPM limit reached")
            return LLMTreatmentCandidate(
                target_document_id=str(target_doc.id),
                target_reference_match=True,
                treatment_type=TreatmentType.FOLLOWED,
                evidence_quotation=q2,
                page_numbers=[9],
                confidence=0.89,
                rationale="Followed in issue 2.",
            )

    monkeypatch.setattr("app.generation.treatment_analyzer.CitationTreatmentRepository", _FakeTreatmentRepo)

    service = TreatmentAnalysisService(
        settings=Settings(),
        session_factory=lambda: _FakeSession(),  # type: ignore[arg-type]
        llm_client_factory=lambda _s: _FakeGroqClient(),  # type: ignore[arg-type]
    )

    # Run 1: occ1 succeeds, occ2 hits rate limit -> stops safely keeping occ1 committed and occ2 failed
    run1 = service.analyze_corpus(limit=10)
    assert run1.stopped_due_to_rate_limit is True
    assert run1.verified_completed_count == 1
    assert run1.failed_count == 1
    assert run1.remaining_pending_count == 1
    assert records_by_occ[occ1.id].analysis_status == TreatmentAnalysisStatus.COMPLETED
    assert records_by_occ[occ2.id].analysis_status == TreatmentAnalysisStatus.FAILED
    assert len(call_log) == 2

    # Run 2 (resume): skips occ1, retries occ2 (succeeds), marks occ_no_prov INSUFFICIENT_EVIDENCE without LLM call
    should_rate_limit_second = False
    call_log.clear()
    run2 = service.analyze_corpus(limit=10)
    assert run2.stopped_due_to_rate_limit is False
    assert run2.skipped_existing_count == 1
    assert run2.verified_completed_count == 1
    assert run2.insufficient_evidence_count == 1
    assert run2.failed_count == 0
    assert len(call_log) == 1  # only occ2 called Groq; occ_no_prov stopped pre-flight
    assert records_by_occ[occ2.id].analysis_status == TreatmentAnalysisStatus.COMPLETED
    assert records_by_occ[occ_no_prov.id].analysis_status == TreatmentAnalysisStatus.INSUFFICIENT_EVIDENCE

    # Run 3 (duplicate re-run): skips all 3 existing records with 0 LLM calls
    call_log.clear()
    run3 = service.analyze_corpus(limit=10)
    assert run3.skipped_existing_count == 3
    assert run3.analyzed_count == 0
    assert len(call_log) == 0


def test_treatment_api_endpoints_and_unverified_redaction(monkeypatch) -> None:
    """Validate API endpoints, status codes, non-exposure of unverified quotes, and dry-run trigger."""
    citing_doc = _make_doc(filename="Citing.pdf", year=2025)
    target_doc = _make_doc(filename="Target.pdf", year=2020, case_title="Target v. State")
    edge = CitationEdge(
        id=uuid.uuid4(),
        source_document_id=citing_doc.id,
        target_document_id=target_doc.id,
        mention_count=2,
        normalized_citations=["2020:DHC:10"],
        source_page_numbers=[3, 6],
        resolution_method="neutral_citation",
        confidence=0.98,
    )
    edge.source_document = citing_doc
    edge.target_document = target_doc

    verified_rec = CitationTreatment(
        id=uuid.uuid4(),
        extracted_citation_id=uuid.uuid4(),
        citation_edge_id=edge.id,
        source_document_id=citing_doc.id,
        target_document_id=target_doc.id,
        source_passage_id=501,
        source_page_numbers=[3],
        treatment_type=TreatmentType.FOLLOWED,
        analysis_status=TreatmentAnalysisStatus.COMPLETED,
        evidence_quotation="Respectfully following Target v. State, we dismiss.",
        rationale="Followed precedent.",
        confidence=0.93,
        model_provider="groq",
        model_name="openai/gpt-oss-120b",
        verification_passed=True,
        analyzed_at=datetime.now(timezone.utc),
    )
    verified_rec.source_document = citing_doc
    verified_rec.target_document = target_doc

    unverified_rec = CitationTreatment(
        id=uuid.uuid4(),
        extracted_citation_id=uuid.uuid4(),
        citation_edge_id=edge.id,
        source_document_id=citing_doc.id,
        target_document_id=target_doc.id,
        source_passage_id=502,
        source_page_numbers=[6],
        treatment_type=TreatmentType.UNCLEAR,
        analysis_status=TreatmentAnalysisStatus.INSUFFICIENT_EVIDENCE,
        evidence_quotation="DO_NOT_LEAK_UNVERIFIED_QUOTE",
        rationale="Rejected during substring validation.",
        confidence=0.4,
        verification_passed=False,
        rejection_reason="Exact substring mismatch.",
    )
    unverified_rec.source_document = citing_doc
    unverified_rec.target_document = target_doc

    occ1 = ExtractedCitation(
        id=verified_rec.extracted_citation_id,
        original_citation_text="2020:DHC:10",
        normalized_citation="2020:DHC:10",
        cited_case_title="Target v. State",
    )
    occ2 = ExtractedCitation(
        id=unverified_rec.extracted_citation_id,
        original_citation_text="2020:DHC:10",
        normalized_citation="2020:DHC:10",
        cited_case_title="Target v. State",
    )
    verified_rec.extracted_citation = occ1
    unverified_rec.extracted_citation = occ2
    edge.occurrences = [occ1, occ2]

    docs = {citing_doc.id: citing_doc, target_doc.id: target_doc}

    class _FakeDocRepo:
        def __init__(self, _s) -> None:
            pass

        def get_by_id(self, doc_id: uuid.UUID):
            return docs.get(doc_id)

    class _FakeTreatmentRepo:
        def __init__(self, _s) -> None:
            pass

        def list_paginated(self, **_kwargs):
            return ([verified_rec, unverified_rec], 2)

        def list_for_edge(self, req_edge_id: uuid.UUID):
            return [verified_rec, unverified_rec] if req_edge_id == edge.id else []

        def list_for_document(self, req_doc_id: uuid.UUID, **_kwargs):
            if req_doc_id == citing_doc.id:
                return ([verified_rec, unverified_rec], [])
            if req_doc_id == target_doc.id:
                return ([], [verified_rec, unverified_rec])
            return ([], [])

        def get_corpus_stats(self):
            return {
                "total_resolved_occurrences": 2,
                "completed_verified": 1,
                "insufficient_evidence": 1,
                "failed": 0,
                "pending": 0,
                "by_treatment_type": {"FOLLOWED": 1},
            }

    class _FakeSession:
        def scalar(self, *_args, **_kwargs):
            return edge

    class _FakeAnalysisService:
        def analyze_corpus(self, **kwargs):
            from app.generation.treatment_schemas import TreatmentRunSummary

            return TreatmentRunSummary(
                dry_run=bool(kwargs.get("dry_run")),
                candidates_scanned=49,
                analyzed_count=10,
                verified_completed_count=0,
                insufficient_evidence_count=0,
                failed_count=0,
                skipped_existing_count=0,
                remaining_pending_count=39,
            )

    monkeypatch.setattr("app.api.v1.citations.CitationTreatmentRepository", _FakeTreatmentRepo)
    monkeypatch.setattr("app.api.v1.documents.DocumentRepository", _FakeDocRepo)
    monkeypatch.setattr("app.api.v1.documents.CitationTreatmentRepository", _FakeTreatmentRepo)

    stub_sf = lambda: nullcontext(_FakeSession())
    app = create_app()
    app.dependency_overrides[get_citations_session_factory] = lambda: stub_sf
    app.dependency_overrides[get_db_session_factory] = lambda: stub_sf
    app.dependency_overrides[get_treatment_analysis_service] = lambda: _FakeAnalysisService()
    client = TestClient(app)

    # 1. GET /citations/treatments
    list_resp = client.get("/api/v1/citations/treatments")
    assert list_resp.status_code == 200
    body = list_resp.json()
    assert body["disclaimer"] == TREATMENT_DISCLAIMER
    assert body["total"] == 2
    assert body["treatments"][0]["evidence_quotation"] == "Respectfully following Target v. State, we dismiss."
    # Unverified quote MUST be redacted
    assert body["treatments"][1]["evidence_quotation"] is None

    # 2. GET /citations/edges/{edge_id}/treatments
    edge_resp = client.get(f"/api/v1/citations/edges/{edge.id}/treatments")
    assert edge_resp.status_code == 200
    e_body = edge_resp.json()
    assert e_body["summary"]["dominant_treatment"] == "FOLLOWED"
    assert e_body["summary"]["verified_occurrence_count"] == 1
    assert e_body["summary"]["insufficient_evidence_count"] == 1

    # 3. GET /documents/{doc_id}/treatments
    doc_resp = client.get(f"/api/v1/documents/{target_doc.id}/treatments")
    assert doc_resp.status_code == 200
    d_body = doc_resp.json()
    assert d_body["incoming_verified_count"] == 1
    assert d_body["outgoing_verified_count"] == 0
    assert client.get(f"/api/v1/documents/{uuid.uuid4()}/treatments").status_code == 404

    # 4. POST /citations/treatments/analyze (dry-run)
    run_resp = client.post(
        "/api/v1/citations/treatments/analyze",
        json={"dry_run": True, "limit": 10},
    )
    assert run_resp.status_code == 200
    assert run_resp.json()["dry_run"] is True
    assert run_resp.json()["candidates_scanned"] == 49
