"""Focused tests for Phase 3 deterministic citation extraction, resolution, persistence, and graph API."""

from __future__ import annotations

import uuid
from contextlib import nullcontext

from fastapi.testclient import TestClient

from app.api.v1.citations import LEGAL_CITATION_DISCLAIMER, get_citations_session_factory
from app.api.v1.documents import get_db_session_factory
from app.db.models.citation_edge import CitationEdge
from app.db.models.document import Document
from app.db.models.document_metadata import DocumentMetadata
from app.db.models.document_page import DocumentPage
from app.db.models.enums import (
    CitationResolutionStatus,
    CommercialStatus,
    DocumentType,
    ExtractionMethod,
    PageExtractionStatus,
    ProcessingStatus,
)
from app.db.models.extracted_citation import ExtractedCitation
from app.db.models.passage import Passage
from app.db.models.passage_page_span import PassagePageSpan
from app.db.repositories.citation_repository import (
    CitationRepository,
    PreparedCitationRecord,
    compute_occurrence_hash,
)
from app.main import create_app
from app.services.citation_extractor import (
    extract_citations_for_document,
    extract_citations_from_passage,
)
from app.services.citation_resolver import CorpusCitationResolver, normalize_case_number_key


def _make_doc(
    *,
    filename: str,
    court: str = "High Court of Delhi",
    year: int = 2024,
    case_type: str = "O.M.P. (COMM)",
    case_number: str = "O.M.P. (COMM)/217/2022",
    case_title: str = "O.M.P. (COMM)/217/2022 of Alpha Infra Ltd Vs Beta Energy Corp",
) -> Document:
    return Document(
        id=uuid.uuid4(),
        original_filename=filename,
        local_filename=f"{year}_{filename}",
        relative_path=f"judgments/selected_2024_2025/{year}_{filename}",
        sha256_hash=uuid.uuid4().hex * 2,
        file_size_bytes=5000,
        page_count=5,
        court_name=court,
        aws_bench="dhcdb",
        year=year,
        case_type=case_type,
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
    chunk_index: int,
    start_char: int,
    content: str,
    page_number: int = 1,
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
        start_char=start_char,
        end_char=start_char + len(content),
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


def test_supported_indian_citation_formats_and_normalization() -> None:
    doc = _make_doc(filename="Sample.pdf")
    text = (
        "Reliance was placed on Associate Builders v. DDA, (2015) 3\nSCC 49, "
        "State of Maharashtra v. Hindustan Construction Co., (2010) (4)\nSCC (518), "
        "1994 Supp\n(1) SCC 644, 2019 SCC OnLine SC 1638, (2021) SCC Online Cal 1601, "
        "AIR 2019 SC 5041, [2023] 4 S.C.R. 120, 2024:DHC:1234-DB, 2024 INSC 55, "
        "2023 LiveLaw (SC) 417, (2021) 4 HCC (Del) 642, ILR 1948 Bom 1, "
        "250 (2018) DLT 100, MANU/SC/0123/2020, Civil Appeal No. 456 of 2021, "
        "and the judgment in O.M.P.(COMM) 217/2022."
    )
    passage = _make_passage(passage_id=1, doc=doc, chunk_index=0, start_char=0, content=text, page_number=4)
    extracted = extract_citations_from_passage(passage)
    normalized = {item.normalized_citation for item in extracted}

    assert "(2015) 3 SCC 49" in normalized
    assert "(2010) 4 SCC 518" in normalized
    assert "1994 Supp (1) SCC 644" in normalized
    assert "2019 SCC OnLine SC 1638" in normalized
    assert "2021 SCC OnLine Cal 1601" in normalized
    assert "AIR 2019 SC 5041" in normalized
    assert "[2023] 4 SCR 120" in normalized
    assert "2024:DHC:1234-DB" in normalized
    assert "2024 INSC 55" in normalized
    assert "2023 LiveLaw (SC) 417" in normalized
    assert "(2021) 4 HCC (Del) 642" in normalized
    assert "ILR 1948 Bom 1" in normalized
    assert "250 (2018) DLT 100" in normalized
    assert "MANU/SC/0123/2020" in normalized
    assert "Civil Appeal No. 456 of 2021" in normalized
    assert "O.M.P.(COMM) 217/2022" in normalized
    assert all(item.source_page_numbers == [4] for item in extracted)


def test_statutory_references_dates_and_boilerplate_not_extracted() -> None:
    doc = _make_doc(filename="StatutesOnly.pdf")
    text = (
        "Under Section 34 of the Arbitration and Conciliation Act, 1996, and Section 34(2A) "
        "read with Article 226 of the Constitution of India and Order XXXIX Rule 1 CPC, "
        "this application I.A. 36323/2024 listed on 13.08.2024 is adjourned. "
        "Page 5 of 27. Neutral Citation : Yes/No. "
        "Mr. A. Sharma, Advs. v. Respondent Party Corp. "
        "The Order is downloaded from the DHC Server on 21/05/2025."
    )
    passage = _make_passage(passage_id=2, doc=doc, chunk_index=0, start_char=0, content=text, page_number=1)
    assert extract_citations_from_passage(passage) == []


def test_overlapping_passages_deduplicate_exact_same_occurrence() -> None:
    doc = _make_doc(filename="Overlap.pdf")
    shared_text = "Court followed (2019) 20 SCC 1 on patent illegality."
    p0 = _make_passage(
        passage_id=10,
        doc=doc,
        chunk_index=0,
        start_char=0,
        content="Intro text. " + shared_text,
        page_number=2,
    )
    p1 = _make_passage(
        passage_id=11,
        doc=doc,
        chunk_index=1,
        start_char=12,  # shared_text sits at exact global_char_start=27 in both!
        content=shared_text + " Further reasoning.",
        page_number=2,
    )
    deduped = extract_citations_for_document([p0, p1])
    assert len(deduped) == 1
    assert deduped[0].normalized_citation == "(2019) 20 SCC 1"
    assert deduped[0].source_passage_id == 10


def test_corpus_resolution_exactness_anti_overlap_and_self_citation_prevention() -> None:
    doc_citing = _make_doc(
        filename="Citing.pdf",
        case_type="ARB.P.",
        case_number="ARB.P./10/2025",
        case_title="ARB.P./10/2025 of Delta Builders Ltd Vs Northern Grid Corp",
        year=2025,
    )
    doc_target_neutral = _make_doc(
        filename="TargetNeutral.pdf",
        case_type="O.M.P. (COMM)",
        case_number="O.M.P. (COMM)/217/2022",
        case_title="O.M.P. (COMM)/217/2022 of Sandvik Intellectual Property AB Vs Sanvik Coresoft LLP",
        year=2024,
    )
    doc_other_sandvik = _make_doc(
        filename="OtherSandvik.pdf",
        case_type="CS(COMM)",
        case_number="CS(COMM)/585/2021",
        case_title="CS(COMM)/585/2021 of Sandvik Intellectual Property AB Vs Mr. Kalyan Singh",
        year=2024,
    )
    meta_target = DocumentMetadata(
        document_id=doc_target_neutral.id,
        version=1,
        is_current=True,
        extraction_method=ExtractionMethod.PARQUET_SEED,
        field_provenance_json={"neutral_citation": "2024:DHC:5500"},
    )

    resolver = CorpusCitationResolver(
        [doc_citing, doc_target_neutral, doc_other_sandvik],
        metadata_by_doc={doc_target_neutral.id: meta_target},
    )

    text = (
        "1. Relying on 2024:DHC:5500 and order in O.M.P. (COMM)/217/2022. "
        "2. Following judgment in ARB.P./10/2025. "
        "3. In Sandvik Intellectual Property AB v. Mr. Kalyan Singh, 2024 SCC OnLine Del 9999. "
        "4. Partial party overlap Sandvik Intellectual Property AB v. Unrelated Third Party Ltd, (2024) 1 SCC 1. "
        "5. Landmark external case (2015) 3 SCC 49."
    )
    passage = _make_passage(passage_id=50, doc=doc_citing, chunk_index=0, start_char=0, content=text, page_number=3)
    cands = extract_citations_for_document([passage])
    by_norm = {c.normalized_citation: c for c in cands}

    # Neutral matches doc_target_neutral
    r_neutral = resolver.resolve(
        source_document_id=doc_citing.id,
        candidate=by_norm["2024:DHC:5500"],
    )
    assert r_neutral.resolution_status == "resolved"
    assert r_neutral.target_document_id == doc_target_neutral.id
    assert r_neutral.resolution_method == "neutral_citation"

    # Exact case number resolves to doc_target_neutral
    r_case = resolver.resolve(
        source_document_id=doc_citing.id,
        candidate=by_norm["O.M.P. (COMM)/217/2022"],
    )
    assert r_case.resolution_status == "resolved"
    assert r_case.target_document_id == doc_target_neutral.id
    assert r_case.resolution_method == "case_number"
    assert normalize_case_number_key("I.A. 36323/2024") != normalize_case_number_key("OA/23/2024")

    # Self-citation ARB.P./10/2025 MUST stay unresolved / never resolve to self
    r_self = resolver.resolve(
        source_document_id=doc_citing.id,
        candidate=by_norm["ARB.P./10/2025"],
    )
    assert r_self.resolution_status == "unresolved"
    assert r_self.target_document_id is None

    # Full two-party title match resolves strictly to doc_other_sandvik
    r_title = resolver.resolve(
        source_document_id=doc_citing.id,
        candidate=by_norm["2024 SCC OnLine Del 9999"],
    )
    assert r_title.resolution_status == "resolved"
    assert r_title.target_document_id == doc_other_sandvik.id
    assert r_title.resolution_method == "exact_case_title"

    # Partial one-side word overlap MUST remain unresolved
    r_partial = resolver.resolve(
        source_document_id=doc_citing.id,
        candidate=by_norm["(2024) 1 SCC 1"],
    )
    assert r_partial.resolution_status == "unresolved"
    assert r_partial.target_document_id is None

    # External SC case stays unresolved
    r_ext = resolver.resolve(
        source_document_id=doc_citing.id,
        candidate=by_norm["(2015) 3 SCC 49"],
    )
    assert r_ext.resolution_status == "unresolved"


def test_sync_document_citations_deduplicates_edges_and_is_idempotent() -> None:
    src_doc = _make_doc(filename="Src.pdf")
    tgt_doc = _make_doc(filename="Tgt.pdf", case_number="ARB.P./99/2024")
    p1 = _make_passage(
        passage_id=71,
        doc=src_doc,
        chunk_index=0,
        start_char=0,
        content="See 2024:DHC:111 on page 1. Also (2015) 3 SCC 49.",
        page_number=1,
    )
    p2 = _make_passage(
        passage_id=72,
        doc=src_doc,
        chunk_index=1,
        start_char=200,
        content="Reiterating 2024:DHC:111 again on page 5.",
        page_number=5,
    )
    cands = extract_citations_for_document([p1, p2])

    class _FakeScalarResult:
        def __init__(self, rows) -> None:
            self._rows = rows

        def all(self):
            return self._rows

    # Simulated stateful in-memory store for CitationRepository.sync_document_citations
    stored_edges: list[CitationEdge] = []
    stored_occs: list[ExtractedCitation] = []
    executed_deletes: list[str] = []

    class _MockSession:
        def scalars(self, stmt):
            entity = stmt.column_descriptions[0]["entity"]
            if entity is CitationEdge:
                return _FakeScalarResult(list(stored_edges))
            if entity is ExtractedCitation:
                return _FakeScalarResult(list(stored_occs))
            return _FakeScalarResult([])

        def add(self, obj) -> None:
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            if isinstance(obj, CitationEdge):
                stored_edges.append(obj)
            elif isinstance(obj, ExtractedCitation):
                stored_occs.append(obj)

        def execute(self, stmt):
            executed_deletes.append(str(stmt))
            return None

        def flush(self) -> None:
            return None

    resolver = CorpusCitationResolver(
        [src_doc, tgt_doc],
        metadata_by_doc={
            tgt_doc.id: DocumentMetadata(
                document_id=tgt_doc.id,
                version=1,
                is_current=True,
                extraction_method=ExtractionMethod.PARQUET_SEED,
                field_provenance_json={"neutral_citation": "2024:DHC:111"},
            )
        },
    )
    prepared = [
        PreparedCitationRecord(
            candidate=c,
            resolution=resolver.resolve(source_document_id=src_doc.id, candidate=c),
            occurrence_hash=compute_occurrence_hash(
                source_document_id=src_doc.id,
                normalized_citation=c.normalized_citation,
                global_char_start=c.global_char_start,
            ),
        )
        for c in cands
    ]

    repo = CitationRepository(_MockSession())  # type: ignore[arg-type]
    stats1 = repo.sync_document_citations(source_document_id=src_doc.id, prepared=prepared)
    assert stats1.extracted_new == 3
    assert stats1.resolved == 2
    assert stats1.unresolved == 1
    assert stats1.edges_active == 1
    assert len(stored_edges) == 1
    assert stored_edges[0].mention_count == 2
    assert stored_edges[0].source_page_numbers == [1, 5]
    assert stored_edges[0].normalized_citations == ["2024:DHC:111"]

    # Re-running with identical data must reuse all 3 occurrences and keep 1 edge
    stats2 = repo.sync_document_citations(source_document_id=src_doc.id, prepared=prepared)
    assert stats2.extracted_new == 0
    assert stats2.reused_unchanged == 3
    assert stats2.updated == 0
    assert stats2.edges_active == 1
    assert len(stored_edges) == 1
    assert len(stored_occs) == 3


def test_graph_and_document_citations_endpoints(monkeypatch) -> None:
    doc_a = _make_doc(filename="JudgmentA.pdf", court="High Court of Delhi", year=2025)
    doc_b = _make_doc(filename="JudgmentB.pdf", court="Madras High Court", year=2024)
    edge = CitationEdge(
        id=uuid.uuid4(),
        source_document_id=doc_a.id,
        target_document_id=doc_b.id,
        mention_count=2,
        normalized_citations=["2024:MHC:10"],
        source_page_numbers=[2, 4],
        resolution_method="neutral_citation",
        confidence=0.99,
    )
    edge.source_document = doc_a
    edge.target_document = doc_b

    occ_resolved = ExtractedCitation(
        id=uuid.uuid4(),
        source_document_id=doc_a.id,
        target_document_id=doc_b.id,
        graph_edge_id=edge.id,
        source_passage_id=101,
        original_citation_text="2024:MHC:10",
        normalized_citation="2024:MHC:10",
        citation_type="neutral_hc",
        cited_case_title="Alpha v. Beta",
        source_page_numbers=[2],
        context_excerpt="...relied on Alpha v. Beta, 2024:MHC:10...",
        char_start=120,
        occurrence_hash="h1" * 32,
        resolution_status=CitationResolutionStatus.RESOLVED,
        resolution_method="neutral_citation",
        extraction_method="deterministic_parser_v1",
        confidence=0.99,
    )
    occ_resolved.source_document = doc_a
    occ_resolved.target_document = doc_b

    occ_unresolved = ExtractedCitation(
        id=uuid.uuid4(),
        source_document_id=doc_a.id,
        target_document_id=None,
        graph_edge_id=None,
        source_passage_id=102,
        original_citation_text="(2015) 3 SCC 49",
        normalized_citation="(2015) 3 SCC 49",
        citation_type="scc",
        cited_case_title="Associate Builders v. DDA",
        source_page_numbers=[4],
        context_excerpt="...Associate Builders v. DDA, (2015) 3 SCC 49...",
        char_start=450,
        occurrence_hash="h2" * 32,
        resolution_status=CitationResolutionStatus.UNRESOLVED,
        resolution_method=None,
        extraction_method="deterministic_parser_v1",
        confidence=0.96,
    )
    occ_unresolved.source_document = doc_a
    occ_unresolved.target_document = None

    docs = {doc_a.id: doc_a, doc_b.id: doc_b}

    class _FakeDocRepo:
        def __init__(self, _s) -> None:
            pass

        def get_by_id(self, doc_id: uuid.UUID):
            return docs.get(doc_id)

    class _FakeCitRepo:
        def __init__(self, _s) -> None:
            pass

        def query_graph(self, *, document_id=None, court=None, year=None, limit=50):
            return {
                "nodes": [doc_a, doc_b],
                "edges": [edge],
                "outgoing_counts": {doc_a.id: 2},
                "incoming_counts": {doc_b.id: 1},
                "unresolved_counts": {doc_a.id: 1},
                "stats": {
                    "total_occurrences": 2,
                    "unique_normalized_references": 2,
                    "resolved_occurrences": 1,
                    "unresolved_occurrences": 1,
                    "total_edges": 1,
                },
            }

        def list_occurrences_by_source(self, source_document_id: uuid.UUID):
            if source_document_id == doc_a.id:
                return [occ_resolved, occ_unresolved]
            return []

        def list_incoming_occurrences(self, target_document_id: uuid.UUID):
            if target_document_id == doc_b.id:
                return [occ_resolved]
            return []

    class _FakeTreatmentRepo:
        def __init__(self, _s) -> None:
            pass

        def summarize_edges(self, _edges):
            return {}

        def get_corpus_stats(self):
            return {
                "total_resolved_occurrences": 1,
                "completed_verified": 0,
                "insufficient_evidence": 0,
                "failed": 0,
                "pending": 1,
                "by_treatment_type": {},
            }

    monkeypatch.setattr("app.api.v1.citations.DocumentRepository", _FakeDocRepo)
    monkeypatch.setattr("app.api.v1.citations.CitationRepository", _FakeCitRepo)
    monkeypatch.setattr("app.api.v1.citations.CitationTreatmentRepository", _FakeTreatmentRepo)
    monkeypatch.setattr("app.api.v1.documents.DocumentRepository", _FakeDocRepo)
    monkeypatch.setattr("app.api.v1.documents.CitationRepository", _FakeCitRepo)

    stub_sf = lambda: nullcontext(object())
    app = create_app()
    app.dependency_overrides[get_citations_session_factory] = lambda: stub_sf
    app.dependency_overrides[get_db_session_factory] = lambda: stub_sf
    client = TestClient(app)

    # 1. Graph endpoint
    g_resp = client.get("/api/v1/citations/graph", params={"limit": 25})
    assert g_resp.status_code == 200
    g_body = g_resp.json()
    assert g_body["disclaimer"] == LEGAL_CITATION_DISCLAIMER
    assert len(g_body["nodes"]) == 2
    assert len(g_body["edges"]) == 1
    assert g_body["edges"][0]["mention_count"] == 2
    assert "relative_path" not in str(g_body)
    assert "selected_2024_2025" not in str(g_body)

    # 2. Missing document on graph and document citations -> 404
    missing_id = str(uuid.uuid4())
    assert client.get("/api/v1/citations/graph", params={"document_id": missing_id}).status_code == 404
    assert client.get(f"/api/v1/documents/{missing_id}/citations").status_code == 404

    # 3. Document A outgoing (1 resolved + 1 unresolved) & Document B incoming (1 resolved)
    a_resp = client.get(f"/api/v1/documents/{doc_a.id}/citations")
    assert a_resp.status_code == 200
    a_body = a_resp.json()
    assert a_body["resolved_outgoing_count"] == 1
    assert a_body["unresolved_outgoing_count"] == 1
    assert a_body["incoming_count"] == 0
    assert a_body["outgoing_citations"][0]["source_page_numbers"] == [2]

    b_resp = client.get(f"/api/v1/documents/{doc_b.id}/citations")
    assert b_resp.status_code == 200
    b_body = b_resp.json()
    assert b_body["incoming_count"] == 1
    assert b_body["incoming_citations"][0]["source_document_id"] == str(doc_a.id)
    assert b_body["incoming_citations"][0]["normalized_citation"] == "2024:MHC:10"
