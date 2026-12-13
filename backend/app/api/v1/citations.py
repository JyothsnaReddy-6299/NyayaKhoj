"""Citation graph endpoints exposing corpus citation links without implying treatment."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.db.repositories import CitationRepository, DocumentRepository
from app.db.session import DatabaseNotConfiguredError, get_session_factory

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


class CitationGraphStats(BaseModel):
    """Aggregate corpus citation extraction and resolution counts."""

    total_occurrences: int
    unique_normalized_references: int
    resolved_occurrences: int
    unresolved_occurrences: int
    total_edges: int


class CitationGraphResponse(BaseModel):
    """Bounded citation graph response for GET /api/v1/citations/graph."""

    nodes: list[CitationGraphNode]
    edges: list[CitationGraphEdge]
    stats: CitationGraphStats
    limit: int
    disclaimer: str = LEGAL_CITATION_DISCLAIMER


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
        limit=limit,
        disclaimer=LEGAL_CITATION_DISCLAIMER,
    )
