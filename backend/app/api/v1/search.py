"""Search endpoint supporting BM25, Gemini semantic search, and RRF hybrid retrieval."""

import uuid
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import get_hybrid_retriever
from app.db.repositories import DocumentRepository
from app.db.session import DatabaseNotConfiguredError, get_session_factory
from app.retrieval.embeddings.base import (
    EmbeddingConfigError,
    EmbeddingProviderError,
    EmbeddingQuotaError,
)
from app.retrieval.exceptions import IndexMissingError, IndexStaleError
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.schemas import RetrievalMode, SearchFilters

router = APIRouter(tags=["search"])


def get_search_session_factory() -> sessionmaker[Session]:
    """Provide SQLAlchemy sessionmaker for search facets (overridable in tests)."""
    return get_session_factory()


class SearchRequest(BaseModel):
    """Request payload for POST /api/v1/search."""

    query: str = Field(..., min_length=1, max_length=1000)
    mode: RetrievalMode = Field(default="hybrid")
    top_k: int = Field(default=5, ge=1, le=50)
    filters: SearchFilters | None = Field(default=None)
    issue_aware: bool = Field(default=False)
    max_passages_per_doc: int = Field(default=2, ge=1, le=10)
    diversity_mode: Literal["adaptive", "fixed_cap"] = Field(default="adaptive")

    @field_validator("query")
    @classmethod
    def _validate_non_blank_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query must contain non-whitespace characters.")
        return stripped


class SearchResultItemResponse(BaseModel):
    """Hydrated passage result with document metadata, page provenance, and ranking scores."""

    passage_id: int
    passage_text: str
    document_id: uuid.UUID
    original_filename: str
    local_filename: str
    court: str | None
    year: int | None
    bench: str | None
    document_type: str
    commercial_status: str
    physical_page_numbers: list[int]
    bm25_rank: int | None = None
    bm25_score: float | None = None
    semantic_rank: int | None = None
    semantic_similarity: float | None = None
    rrf_score: float | None = None
    baseline_rank: int | None = None
    evidence_classification: dict[str, Any] | None = None


class SearchResponse(BaseModel):
    """Structured response payload for POST /api/v1/search."""

    query: str
    mode: RetrievalMode
    top_k: int
    total_results: int
    timing_ms: float
    index_metadata: dict[str, Any]
    results: list[SearchResultItemResponse]
    filters: SearchFilters | None = None
    issue_profile: dict[str, Any] | None = None
    statutory_context_results: list[SearchResultItemResponse] | None = None


class StringFacetItem(BaseModel):
    value: str
    document_count: int


class IntFacetItem(BaseModel):
    value: int
    document_count: int


class MissingMetadataCounts(BaseModel):
    court: int
    year: int
    bench: int


class SearchFilterFacetsResponse(BaseModel):
    """Live distinct document filter facets returned by GET /api/v1/search/filters."""

    total_documents: int
    courts: list[StringFacetItem]
    years: list[IntFacetItem]
    benches: list[StringFacetItem]
    document_types: list[StringFacetItem]
    commercial_statuses: list[StringFacetItem]
    missing_counts: MissingMetadataCounts


@router.get(
    "/search/filters",
    response_model=SearchFilterFacetsResponse,
    summary="List live document filter facets from PostgreSQL",
)
def get_search_filter_facets(
    session_factory: sessionmaker[Session] = Depends(get_search_session_factory),
) -> SearchFilterFacetsResponse:
    """Return actual distinct metadata facet values and document counts from PostgreSQL."""
    try:
        with session_factory() as session:
            facets = DocumentRepository(session).get_filter_facets()
    except DatabaseNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while loading search filter facets.",
        ) from exc

    return SearchFilterFacetsResponse(**facets)  # type: ignore[arg-type]


def _to_search_item_response(item: Any) -> SearchResultItemResponse:
    ev_cls = getattr(item, "evidence_classification", None)
    return SearchResultItemResponse(
        passage_id=item.passage_id,
        passage_text=item.passage_text,
        document_id=item.document_id,
        original_filename=item.original_filename,
        local_filename=item.local_filename,
        court=item.court,
        year=item.year,
        bench=item.bench,
        document_type=item.document_type,
        commercial_status=item.commercial_status,
        physical_page_numbers=item.physical_page_numbers,
        bm25_rank=item.bm25_rank,
        bm25_score=item.bm25_score,
        semantic_rank=item.semantic_rank,
        semantic_similarity=item.semantic_similarity,
        rrf_score=item.rrf_score,
        baseline_rank=getattr(item, "baseline_rank", None),
        evidence_classification=ev_cls.to_dict() if ev_cls is not None else None,
    )


@router.post("/search", response_model=SearchResponse, summary="Search legal passages")
def search_passages(
    payload: SearchRequest,
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
) -> SearchResponse:
    """Execute BM25, semantic, or hybrid RRF search across ingested passages."""
    try:
        search_kwargs: dict[str, Any] = {
            "query": payload.query,
            "mode": payload.mode,
            "top_k": payload.top_k,
            "filters": payload.filters,
        }
        if payload.issue_aware:
            search_kwargs["issue_aware"] = True
            search_kwargs["max_passages_per_doc"] = payload.max_passages_per_doc
            if payload.diversity_mode != "adaptive":
                search_kwargs["diversity_mode"] = payload.diversity_mode
        result = retriever.search(**search_kwargs)
    except DatabaseNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while hydrating search results.",
        ) from exc
    except IndexMissingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except IndexStaleError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except EmbeddingConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except EmbeddingQuotaError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except EmbeddingProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    issue_profile_obj = getattr(result, "issue_profile", None)
    stat_ctx = getattr(result, "statutory_context_results", None) or []

    return SearchResponse(
        query=result.query,
        mode=result.mode,
        top_k=result.top_k,
        total_results=len(result.results),
        timing_ms=result.timing_ms,
        index_metadata=result.index_metadata,
        results=[_to_search_item_response(item) for item in result.results],
        filters=result.filters,
        issue_profile=issue_profile_obj.to_dict() if issue_profile_obj is not None else None,
        statutory_context_results=(
            [_to_search_item_response(item) for item in stat_ctx]
            if payload.issue_aware
            else None
        ),
    )
