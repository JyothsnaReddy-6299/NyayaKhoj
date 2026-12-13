"""Citation graph endpoints exposing corpus citation links without implying treatment."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, joinedload, sessionmaker

from app.api.deps import get_treatment_analysis_service
from app.db.models.citation_edge import CitationEdge
from app.db.models.citation_treatment import CitationTreatment
from app.db.models.enums import TreatmentAnalysisStatus, TreatmentType
from app.db.repositories import (
    CitationRepository,
    CitationTreatmentRepository,
    DocumentRepository,
)
from app.db.repositories.treatment_repository import summarize_edge_treatments
from app.db.session import DatabaseNotConfiguredError, get_session_factory
from app.generation.exceptions import GroqConfigError
from app.generation.treatment_analyzer import TreatmentAnalysisService
from app.generation.treatment_schemas import (
    TREATMENT_DISCLAIMER,
    EdgeTreatmentSummary,
    TreatmentOccurrenceRecord,
    TreatmentRunSummary,
)

router = APIRouter(prefix="/citations", tags=["citations"])

LEGAL_CITATION_DISCLAIMER = (
    "Citation edges represent textual case references extracted deterministically from ingested "
    "judgments. A citation alone does not establish binding precedent, subsequent judicial "
    "treatment (followed, affirmed, distinguished, questioned, or overruled), or court hierarchy."
)


def get_citations_session_factory() -> sessionmaker[Session]:
    """Provide SQLAlchemy sessionmaker for citation graph routes (overridable in tests)."""
    return get_session_factory()


class CitationGraphNode(BaseModel):
    """Corpus judgment node inside the citation graph (no local filesystem paths)."""

    document_id: uuid.UUID
    original_filename: str
    case_title: str | None = None
    court_name: str | None = None
    year: int | None = None
    case_type: str | None = None
    case_number: str | None = None
    document_type: str
    commercial_status: str
    outgoing_citation_count: int = 0
    incoming_citation_count: int = 0
    unresolved_citation_count: int = 0


class CitationGraphEdge(BaseModel):
    """Deduplicated resolved directed edge from citing document to cited corpus document."""

    edge_id: uuid.UUID
    source_document_id: uuid.UUID
    target_document_id: uuid.UUID
    source_filename: str
    target_filename: str
    mention_count: int
    normalized_citations: list[str] = Field(default_factory=list)
    source_page_numbers: list[int] = Field(default_factory=list)
    resolution_method: str
    confidence: float | None = None
    treatment_summary: EdgeTreatmentSummary | None = None


class CitationGraphStats(BaseModel):
    """Aggregate corpus citation extraction and resolution counts."""

    total_occurrences: int
    unique_normalized_references: int
    resolved_occurrences: int
    unresolved_occurrences: int
    total_edges: int


class CorpusTreatmentStats(BaseModel):
    """Aggregate treatment classification and verification status counts across resolved occurrences."""

    total_resolved_occurrences: int = 0
    completed_verified: int = 0
    insufficient_evidence: int = 0
    failed: int = 0
    pending: int = 0
    by_treatment_type: dict[str, int] = Field(default_factory=dict)


class CitationGraphResponse(BaseModel):
    """Bounded citation graph response for GET /api/v1/citations/graph."""

    nodes: list[CitationGraphNode]
    edges: list[CitationGraphEdge]
    stats: CitationGraphStats
    treatment_stats: CorpusTreatmentStats | None = None
    limit: int
    disclaimer: str = LEGAL_CITATION_DISCLAIMER


class TreatmentsListResponse(BaseModel):
    """Paginated response for GET /api/v1/citations/treatments."""

    total: int
    limit: int
    offset: int
    stats: CorpusTreatmentStats
    treatments: list[TreatmentOccurrenceRecord]
    disclaimer: str = TREATMENT_DISCLAIMER


class EdgeTreatmentsResponse(BaseModel):
    """Detailed occurrence-level treatments for a single citation edge."""

    edge_id: uuid.UUID
    source_document_id: uuid.UUID
    target_document_id: uuid.UUID
    source_filename: str
    target_filename: str
    mention_count: int
    summary: EdgeTreatmentSummary
    occurrences: list[TreatmentOccurrenceRecord]
    disclaimer: str = TREATMENT_DISCLAIMER


class AnalyzeTreatmentsRequest(BaseModel):
    """Bounded trigger payload for POST /api/v1/citations/treatments/analyze."""

    document_id: uuid.UUID | None = None
    edge_id: uuid.UUID | None = None
    limit: int = Field(default=10, ge=1, le=50)
    dry_run: bool = False
    force: bool = False
    retry_failed: bool = True
    include_insufficient: bool = False
    delay_seconds: float = Field(default=1.0, ge=0.0, le=30.0)


def treatment_to_schema(row: CitationTreatment) -> TreatmentOccurrenceRecord:
    """Map ORM CitationTreatment to API schema without leaking unverified quotes."""
    is_verified = (
        row.analysis_status == TreatmentAnalysisStatus.COMPLETED
        and bool(row.verification_passed)
    )
    safe_quote = row.evidence_quotation if is_verified else None
    return TreatmentOccurrenceRecord(
        treatment_id=row.id,
        extracted_citation_id=row.extracted_citation_id,
        citation_edge_id=row.citation_edge_id,
        source_document_id=row.source_document_id,
        source_filename=row.source_document.original_filename if row.source_document else None,
        source_case_title=row.source_document.case_title if row.source_document else None,
        target_document_id=row.target_document_id,
        target_filename=row.target_document.original_filename if row.target_document else None,
        target_case_title=row.target_document.case_title if row.target_document else None,
        original_citation_text=(
            row.extracted_citation.original_citation_text if row.extracted_citation else None
        ),
        normalized_citation=(
            row.extracted_citation.normalized_citation if row.extracted_citation else None
        ),
        cited_case_title=(
            row.extracted_citation.cited_case_title if row.extracted_citation else None
        ),
        source_passage_id=row.source_passage_id,
        source_page_numbers=list(row.source_page_numbers or []),
        treatment_type=row.treatment_type,
        analysis_status=row.analysis_status,
        evidence_quotation=safe_quote,
        rationale=row.rationale,
        confidence=row.confidence,
        verification_passed=row.verification_passed,
        rejection_reason=row.rejection_reason,
        error_detail=row.error_detail,
        model_provider=row.model_provider,
        model_name=row.model_name,
        analyzed_at=row.analyzed_at,
    )


@router.get(
    "/graph",
    response_model=CitationGraphResponse,
    summary="Retrieve bounded corpus citation graph nodes and resolved edges",
)
def get_citation_graph(
    document_id: uuid.UUID | None = Query(default=None),
    court: str | None = Query(default=None, max_length=255),
    year: int | None = Query(default=None, ge=1900, le=2100),
    limit: int = Query(default=50, ge=1, le=100),
    session_factory: sessionmaker[Session] = Depends(get_citations_session_factory),
) -> CitationGraphResponse:
    """Return corpus judgment nodes, resolved citation edges, provenance, and summary stats."""
    try:
        with session_factory() as session:
            if document_id is not None:
                doc = DocumentRepository(session).get_by_id(document_id)
                if doc is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Document {document_id} was not found.",
                    )

            cit_repo = CitationRepository(session)
            graph_data = cit_repo.query_graph(
                document_id=document_id,
                court=court,
                year=year,
                limit=limit,
            )
            treatment_repo = CitationTreatmentRepository(session)
            raw_edges: list[CitationEdge] = graph_data["edges"]  # type: ignore[assignment]
            edge_treatment_map = treatment_repo.summarize_edges(raw_edges)
            raw_treatment_stats = treatment_repo.get_corpus_stats()
    except HTTPException:
        raise
    except DatabaseNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while querying citation graph.",
        ) from exc

    outgoing_counts: dict[uuid.UUID, int] = graph_data["outgoing_counts"]  # type: ignore[assignment]
    incoming_counts: dict[uuid.UUID, int] = graph_data["incoming_counts"]  # type: ignore[assignment]
    unresolved_counts: dict[uuid.UUID, int] = graph_data["unresolved_counts"]  # type: ignore[assignment]
    nodes = [
        CitationGraphNode(
            document_id=doc.id,
            original_filename=doc.original_filename,
            case_title=doc.case_title,
            court_name=doc.court_name,
            year=doc.year,
            case_type=doc.case_type,
            case_number=doc.case_number,
            document_type=doc.document_type.value,
            commercial_status=doc.commercial_status.value,
            outgoing_citation_count=outgoing_counts.get(doc.id, 0),
            incoming_citation_count=incoming_counts.get(doc.id, 0),
            unresolved_citation_count=unresolved_counts.get(doc.id, 0),
        )
        for doc in graph_data["nodes"]  # type: ignore[attr-defined]
    ]
    edges = [
        CitationGraphEdge(
            edge_id=edge.id,
            source_document_id=edge.source_document_id,
            target_document_id=edge.target_document_id,
            source_filename=edge.source_document.original_filename,
            target_filename=edge.target_document.original_filename,
            mention_count=edge.mention_count,
            normalized_citations=list(edge.normalized_citations or []),
            source_page_numbers=list(edge.source_page_numbers or []),
            resolution_method=edge.resolution_method,
            confidence=edge.confidence,
            treatment_summary=edge_treatment_map.get(edge.id),
        )
        for edge in graph_data["edges"]  # type: ignore[attr-defined]
    ]
    stats_dict: dict[str, int] = graph_data["stats"]  # type: ignore[assignment]

    return CitationGraphResponse(
        nodes=nodes,
        edges=edges,
        stats=CitationGraphStats(
            total_occurrences=stats_dict["total_occurrences"],
            unique_normalized_references=stats_dict["unique_normalized_references"],
            resolved_occurrences=stats_dict["resolved_occurrences"],
            unresolved_occurrences=stats_dict["unresolved_occurrences"],
            total_edges=stats_dict["total_edges"],
        ),
        treatment_stats=CorpusTreatmentStats(
            total_resolved_occurrences=int(raw_treatment_stats["total_resolved_occurrences"]),  # type: ignore[arg-type]
            completed_verified=int(raw_treatment_stats["completed_verified"]),  # type: ignore[arg-type]
            insufficient_evidence=int(raw_treatment_stats["insufficient_evidence"]),  # type: ignore[arg-type]
            failed=int(raw_treatment_stats["failed"]),  # type: ignore[arg-type]
            pending=int(raw_treatment_stats["pending"]),  # type: ignore[arg-type]
            by_treatment_type=dict(raw_treatment_stats["by_treatment_type"]),  # type: ignore[arg-type]
        ),
        limit=limit,
        disclaimer=LEGAL_CITATION_DISCLAIMER,
    )


@router.get(
    "/treatments",
    response_model=TreatmentsListResponse,
    summary="List judicial treatment analyses and corpus treatment status counts",
)
def list_citation_treatments(
    source_document_id: uuid.UUID | None = Query(default=None),
    target_document_id: uuid.UUID | None = Query(default=None),
    treatment_type: TreatmentType | None = Query(default=None),
    analysis_status: TreatmentAnalysisStatus | None = Query(default=None),
    verified_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session_factory: sessionmaker[Session] = Depends(get_citations_session_factory),
) -> TreatmentsListResponse:
    """Return paginated occurrence-level judicial treatment records with status counts."""
    try:
        with session_factory() as session:
            repo = CitationTreatmentRepository(session)
            rows, total = repo.list_paginated(
                source_document_id=source_document_id,
                target_document_id=target_document_id,
                treatment_type=treatment_type,
                analysis_status=analysis_status,
                verified_only=verified_only,
                limit=limit,
                offset=offset,
            )
            raw_stats = repo.get_corpus_stats()
            items = [treatment_to_schema(row) for row in rows]
    except DatabaseNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while listing citation treatments.",
        ) from exc

    return TreatmentsListResponse(
        total=total,
        limit=limit,
        offset=offset,
        stats=CorpusTreatmentStats(
            total_resolved_occurrences=int(raw_stats["total_resolved_occurrences"]),  # type: ignore[arg-type]
            completed_verified=int(raw_stats["completed_verified"]),  # type: ignore[arg-type]
            insufficient_evidence=int(raw_stats["insufficient_evidence"]),  # type: ignore[arg-type]
            failed=int(raw_stats["failed"]),  # type: ignore[arg-type]
            pending=int(raw_stats["pending"]),  # type: ignore[arg-type]
            by_treatment_type=dict(raw_stats["by_treatment_type"]),  # type: ignore[arg-type]
        ),
        treatments=items,
        disclaimer=TREATMENT_DISCLAIMER,
    )


@router.get(
    "/edges/{edge_id}/treatments",
    response_model=EdgeTreatmentsResponse,
    summary="Retrieve judicial treatment occurrences and summary for one citation edge",
)
def get_edge_treatments(
    edge_id: uuid.UUID,
    session_factory: sessionmaker[Session] = Depends(get_citations_session_factory),
) -> EdgeTreatmentsResponse:
    """Return occurrence-level treatment records and non-collapsing edge summary."""
    try:
        with session_factory() as session:
            edge = session.scalar(
                select(CitationEdge)
                .where(CitationEdge.id == edge_id)
                .options(
                    joinedload(CitationEdge.source_document),
                    joinedload(CitationEdge.target_document),
                    joinedload(CitationEdge.occurrences),
                )
            )
            if edge is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Citation edge {edge_id} was not found.",
                )
            repo = CitationTreatmentRepository(session)
            rows = repo.list_for_edge(edge_id)
            summary = summarize_edge_treatments(
                edge=edge,
                occurrence_ids=[occ.id for occ in edge.occurrences],
                treatments=rows,
            )
            items = [treatment_to_schema(row) for row in rows]
    except HTTPException:
        raise
    except DatabaseNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while fetching edge treatments.",
        ) from exc

    return EdgeTreatmentsResponse(
        edge_id=edge.id,
        source_document_id=edge.source_document_id,
        target_document_id=edge.target_document_id,
        source_filename=edge.source_document.original_filename,
        target_filename=edge.target_document.original_filename,
        mention_count=edge.mention_count,
        summary=summary,
        occurrences=items,
        disclaimer=TREATMENT_DISCLAIMER,
    )


@router.post(
    "/treatments/analyze",
    response_model=TreatmentRunSummary,
    summary="Trigger or resume bounded incremental judicial treatment analysis",
)
def analyze_citation_treatments(
    payload: AnalyzeTreatmentsRequest,
    service: TreatmentAnalysisService = Depends(get_treatment_analysis_service),
) -> TreatmentRunSummary:
    """Analyze pending/failed resolved citations incrementally with strict quotation verification."""
    try:
        return service.analyze_corpus(
            document_id=payload.document_id,
            edge_id=payload.edge_id,
            limit=payload.limit,
            dry_run=payload.dry_run,
            force=payload.force,
            retry_failed=payload.retry_failed,
            include_insufficient=payload.include_insufficient,
            delay_seconds=payload.delay_seconds,
        )
    except GroqConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except DatabaseNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while analyzing citation treatments.",
        ) from exc
