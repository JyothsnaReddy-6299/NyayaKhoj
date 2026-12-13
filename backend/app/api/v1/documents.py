"""Document catalog, comparison, PDF streaming, and citation highlight endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import get_app_settings, get_document_comparison_service
from app.api.v1.citations import LEGAL_CITATION_DISCLAIMER, treatment_to_schema
from app.core.config import Settings
from app.db.models.enums import TreatmentAnalysisStatus, TreatmentType
from app.db.repositories import (
    CitationRepository,
    CitationTreatmentRepository,
    DocumentRepository,
)
from app.generation.treatment_schemas import TREATMENT_DISCLAIMER, TreatmentOccurrenceRecord
from app.db.session import DatabaseNotConfiguredError, get_session_factory
from app.generation.compare_schemas import CompareDocumentsResponse
from app.generation.compare_service import (
    ComparisonDocumentNotFoundError,
    DocumentComparisonService,
    IdenticalDocumentsError,
)
from app.generation.exceptions import (
    GroqConfigError,
    GroqRateLimitError,
    GroqUpstreamError,
    MalformedModelOutputError,
)
from app.services.pdf_highlighter import (
    DocumentFileMissingError,
    DocumentNotFoundError,
    DocumentPathSecurityError,
    get_document_pdf_info,
    resolve_document_highlights,
)

router = APIRouter(prefix="/documents", tags=["documents"])


def get_db_session_factory() -> sessionmaker[Session]:
    """Provide SQLAlchemy sessionmaker for document routes (overridable in tests)."""
    return get_session_factory()


class NormalizedRectResponse(BaseModel):
    """Bounding box normalized to [0, 1] relative to PDF page dimensions."""

    x0: float
    y0: float
    x1: float
    y1: float


class PageHighlightItemResponse(BaseModel):
    """Highlight boxes and fallback provenance for one physical 1-based PDF page."""

    page_number: int
    page_start_char: int | None = None
    page_end_char: int | None = None
    rects: list[NormalizedRectResponse]
    fallback_text: str | None = None
    match_status: str


class DocumentHighlightsResponse(BaseModel):
    """Structured highlight coordinates grouped by ascending physical PDF page number."""

    document_id: uuid.UUID
    passage_id: int
    original_filename: str
    mode: str
    excerpt_matched_in_passage: bool | None = None
    target_pages: list[int]
    pages: list[PageHighlightItemResponse]


class DocumentCatalogItem(BaseModel):
    """Lightweight document summary exposed for comparison judgment selectors."""

    document_id: uuid.UUID
    original_filename: str
    case_title: str | None = None
    court_name: str | None = None
    year: int | None = None
    bench: str | None = None
    case_type: str | None = None
    case_number: str | None = None
    document_type: str
    commercial_status: str
    page_count: int | None = None
    passage_count: int = 0
    needs_ocr: bool = False
    processing_status: str


class DocumentCatalogResponse(BaseModel):
    """Paginated judgment catalog response."""

    total: int
    limit: int
    offset: int
    documents: list[DocumentCatalogItem]


class CompareDocumentsRequest(BaseModel):
    """Request payload for POST /api/v1/documents/compare."""

    document_a_id: uuid.UUID
    document_b_id: uuid.UUID
    focus: str | None = Field(default=None, max_length=300)


@router.get(
    "",
    response_model=DocumentCatalogResponse,
    summary="List ingested documents for judgment selectors",
)
def list_documents_catalog(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    court: str | None = Query(default=None, max_length=255),
    year: int | None = Query(default=None, ge=1900, le=2100),
    search: str | None = Query(default=None, max_length=200),
    session_factory: sessionmaker[Session] = Depends(get_db_session_factory),
) -> DocumentCatalogResponse:
    """Return paginated document metadata and passage counts directly from PostgreSQL."""
    try:
        with session_factory() as session:
            doc_repo = DocumentRepository(session)
            rows, total = doc_repo.list_catalog_documents(
                court=court,
                year=year,
                search=search,
                limit=limit,
                offset=offset,
            )
    except DatabaseNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while listing documents.",
        ) from exc

    return DocumentCatalogResponse(
        total=total,
        limit=limit,
        offset=offset,
        documents=[
            DocumentCatalogItem(
                document_id=doc.id,
                original_filename=doc.original_filename,
                case_title=doc.case_title,
                court_name=doc.court_name,
                year=doc.year,
                bench=doc.bench_label or doc.aws_bench,
                case_type=doc.case_type,
                case_number=doc.case_number,
                document_type=doc.document_type.value,
                commercial_status=doc.commercial_status.value,
                page_count=doc.page_count,
                passage_count=passage_count,
                needs_ocr=doc.needs_ocr,
                processing_status=doc.processing_status.value,
            )
            for doc, passage_count in rows
        ],
    )


@router.post(
    "/compare",
    response_model=CompareDocumentsResponse,
    summary="Generate an evidence-grounded comparison of two selected judgments",
)
def compare_two_judgments(
    payload: CompareDocumentsRequest,
    compare_service: DocumentComparisonService = Depends(get_document_comparison_service),
) -> CompareDocumentsResponse:
    """Compare two selected judgment UUIDs using only their PostgreSQL passages."""
    try:
        return compare_service.compare_documents(
            document_a_id=payload.document_a_id,
            document_b_id=payload.document_b_id,
            focus=payload.focus,
        )
    except IdenticalDocumentsError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ComparisonDocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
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
            detail="Database unavailable while comparing documents.",
        ) from exc
    except GroqConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except GroqRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except (GroqUpstreamError, MalformedModelOutputError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.get(
    "/{document_id}/pdf",
    summary="Stream original judgment PDF by document UUID",
)
def stream_document_pdf(
    document_id: uuid.UUID,
    settings: Settings = Depends(get_app_settings),
    session_factory: sessionmaker[Session] = Depends(get_db_session_factory),
) -> FileResponse:
    """Safely stream an ingested judgment PDF inline without exposing local paths."""
    try:
        pdf_path, safe_filename = get_document_pdf_info(
            document_id=document_id,
            settings=settings,
            session_factory=session_factory,
        )
    except DatabaseNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while resolving document PDF.",
        ) from exc
    except (DocumentNotFoundError, DocumentFileMissingError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except DocumentPathSecurityError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{safe_filename}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=3600",
        },
    )


@router.get(
    "/{document_id}/highlights",
    response_model=DocumentHighlightsResponse,
    summary="Resolve normalized PDF highlight rectangles for a passage or excerpt",
)
def get_document_highlights(
    document_id: uuid.UUID,
    passage_id: int = Query(..., ge=1),
    excerpt: str | None = Query(default=None, max_length=4000),
    settings: Settings = Depends(get_app_settings),
    session_factory: sessionmaker[Session] = Depends(get_db_session_factory),
) -> DocumentHighlightsResponse:
    """Compute normalized PyMuPDF bounding boxes per physical page for citation highlighting."""
    try:
        result = resolve_document_highlights(
            document_id=document_id,
            passage_id=passage_id,
            excerpt=excerpt,
            settings=settings,
            session_factory=session_factory,
        )
    except DatabaseNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while resolving document highlights.",
        ) from exc
    except (DocumentNotFoundError, DocumentFileMissingError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except DocumentPathSecurityError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to parse judgment PDF for highlight extraction.",
        ) from exc

    return DocumentHighlightsResponse(
        document_id=result.document_id,
        passage_id=result.passage_id,
        original_filename=result.original_filename,
        mode=result.mode,
        excerpt_matched_in_passage=result.excerpt_matched_in_passage,
        target_pages=result.target_pages,
        pages=[
            PageHighlightItemResponse(
                page_number=p.page_number,
                page_start_char=p.page_start_char,
                page_end_char=p.page_end_char,
                rects=[
                    NormalizedRectResponse(x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1)
                    for r in p.rects
                ],
                fallback_text=p.fallback_text,
                match_status=p.match_status,
            )
            for p in result.pages
        ],
    )


class CitationOccurrenceItem(BaseModel):
    """Extracted case-law reference occurrence with source and target provenance."""

    citation_record_id: uuid.UUID
    source_document_id: uuid.UUID
    source_filename: str | None = None
    source_case_title: str | None = None
    target_document_id: uuid.UUID | None = None
    target_filename: str | None = None
    target_case_title: str | None = None
    original_citation_text: str
    normalized_citation: str
    citation_type: str
    cited_case_title: str | None = None
    source_passage_id: int | None = None
    source_page_numbers: list[int] = Field(default_factory=list)
    context_excerpt: str
    resolution_status: str
    resolution_method: str | None = None
    extraction_method: str
    confidence: float | None = None


class DocumentCitationsResponse(BaseModel):
    """Outgoing and incoming extracted citations for one judgment document."""

    document_id: uuid.UUID
    original_filename: str
    case_title: str | None = None
    court_name: str | None = None
    year: int | None = None
    outgoing_citations: list[CitationOccurrenceItem]
    incoming_citations: list[CitationOccurrenceItem]
    resolved_outgoing_count: int
    unresolved_outgoing_count: int
    incoming_count: int
    disclaimer: str = LEGAL_CITATION_DISCLAIMER


@router.get(
    "/{document_id}/citations",
    response_model=DocumentCitationsResponse,
    summary="List outgoing and incoming extracted case citations for one judgment",
)
def get_document_citations(
    document_id: uuid.UUID,
    session_factory: sessionmaker[Session] = Depends(get_db_session_factory),
) -> DocumentCitationsResponse:
    """Return resolved/unresolved outgoing citations and resolved incoming corpus citations."""
    try:
        with session_factory() as session:
            doc = DocumentRepository(session).get_by_id(document_id)
            if doc is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Document {document_id} was not found.",
                )

            cit_repo = CitationRepository(session)
            outgoing_rows = cit_repo.list_occurrences_by_source(document_id)
            incoming_rows = cit_repo.list_incoming_occurrences(document_id)

            outgoing_items = [
                CitationOccurrenceItem(
                    citation_record_id=occ.id,
                    source_document_id=occ.source_document_id,
                    source_filename=doc.original_filename,
                    source_case_title=doc.case_title,
                    target_document_id=occ.target_document_id,
                    target_filename=occ.target_document.original_filename if occ.target_document else None,
                    target_case_title=occ.target_document.case_title if occ.target_document else None,
                    original_citation_text=occ.original_citation_text,
                    normalized_citation=occ.normalized_citation,
                    citation_type=occ.citation_type,
                    cited_case_title=occ.cited_case_title,
                    source_passage_id=occ.source_passage_id,
                    source_page_numbers=list(occ.source_page_numbers or []),
                    context_excerpt=occ.context_excerpt,
                    resolution_status=occ.resolution_status.value,
                    resolution_method=occ.resolution_method,
                    extraction_method=occ.extraction_method,
                    confidence=occ.confidence,
                )
                for occ in outgoing_rows
            ]

            incoming_items = [
                CitationOccurrenceItem(
                    citation_record_id=occ.id,
                    source_document_id=occ.source_document_id,
                    source_filename=occ.source_document.original_filename if occ.source_document else None,
                    source_case_title=occ.source_document.case_title if occ.source_document else None,
                    target_document_id=occ.target_document_id,
                    target_filename=doc.original_filename,
                    target_case_title=doc.case_title,
                    original_citation_text=occ.original_citation_text,
                    normalized_citation=occ.normalized_citation,
                    citation_type=occ.citation_type,
                    cited_case_title=occ.cited_case_title,
                    source_passage_id=occ.source_passage_id,
                    source_page_numbers=list(occ.source_page_numbers or []),
                    context_excerpt=occ.context_excerpt,
                    resolution_status=occ.resolution_status.value,
                    resolution_method=occ.resolution_method,
                    extraction_method=occ.extraction_method,
                    confidence=occ.confidence,
                )
                for occ in incoming_rows
            ]

            resolved_out = sum(1 for item in outgoing_items if item.resolution_status == "resolved")
            unresolved_out = len(outgoing_items) - resolved_out

            return DocumentCitationsResponse(
                document_id=doc.id,
                original_filename=doc.original_filename,
                case_title=doc.case_title,
                court_name=doc.court_name,
                year=doc.year,
                outgoing_citations=outgoing_items,
                incoming_citations=incoming_items,
                resolved_outgoing_count=resolved_out,
                unresolved_outgoing_count=unresolved_out,
                incoming_count=len(incoming_items),
                disclaimer=LEGAL_CITATION_DISCLAIMER,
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
            detail="Database unavailable while fetching document citations.",
        ) from exc


class DocumentTreatmentsResponse(BaseModel):
    """Outgoing and incoming verified judicial treatments for a single corpus judgment."""

    document_id: uuid.UUID
    original_filename: str
    case_title: str | None = None
    court_name: str | None = None
    year: int | None = None
    outgoing_treatments: list[TreatmentOccurrenceRecord]
    incoming_treatments: list[TreatmentOccurrenceRecord]
    outgoing_verified_count: int
    incoming_verified_count: int
    disclaimer: str = TREATMENT_DISCLAIMER


@router.get(
    "/{document_id}/treatments",
    response_model=DocumentTreatmentsResponse,
    summary="Retrieve outgoing and incoming judicial treatment records for one judgment",
)
def get_document_treatments(
    document_id: uuid.UUID,
    treatment_type: TreatmentType | None = Query(default=None),
    analysis_status: TreatmentAnalysisStatus | None = Query(default=None),
    session_factory: sessionmaker[Session] = Depends(get_db_session_factory),
) -> DocumentTreatmentsResponse:
    """Return how this judgment treats cited cases (outgoing) and how later judgments treat it (incoming)."""
    try:
        with session_factory() as session:
            doc = DocumentRepository(session).get_by_id(document_id)
            if doc is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Document {document_id} was not found.",
                )

            repo = CitationTreatmentRepository(session)
            outgoing_rows, incoming_rows = repo.list_for_document(
                document_id,
                treatment_type=treatment_type,
                analysis_status=analysis_status,
            )
            outgoing_items = [treatment_to_schema(row) for row in outgoing_rows]
            incoming_items = [treatment_to_schema(row) for row in incoming_rows]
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
            detail="Database unavailable while fetching document treatments.",
        ) from exc

    return DocumentTreatmentsResponse(
        document_id=doc.id,
        original_filename=doc.original_filename,
        case_title=doc.case_title,
        court_name=doc.court_name,
        year=doc.year,
        outgoing_treatments=outgoing_items,
        incoming_treatments=incoming_items,
        outgoing_verified_count=sum(1 for item in outgoing_items if item.verification_passed),
        incoming_verified_count=sum(1 for item in incoming_items if item.verification_passed),
        disclaimer=TREATMENT_DISCLAIMER,
    )
