"""Internal DTOs and schemas for retrieval results, filters, and index status."""

import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.db.models.enums import CommercialStatus, DocumentType
from app.retrieval.evidence_classifier import ClassifiedEvidence
from app.retrieval.issue_analyzer import LegalIssueProfile

RetrievalMode = Literal["bm25", "semantic", "hybrid"]


def _clean_str_list(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    cleaned: list[str] = []
    seen: set[str] = set()
    for val in values:
        stripped = val.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            cleaned.append(stripped)
    return cleaned or None


class SearchFilters(BaseModel):
    """Optional structured legal metadata filters applied prior to ranking."""

    courts: list[str] | None = Field(default=None)
    years: list[int] | None = Field(default=None)
    benches: list[str] | None = Field(default=None)
    document_types: list[DocumentType] | None = Field(default=None)
    commercial_statuses: list[CommercialStatus] | None = Field(default=None)
    filename_contains: str | None = Field(default=None, max_length=120)

    @field_validator("courts", "benches", mode="after")
    @classmethod
    def _normalize_str_lists(cls, value: list[str] | None) -> list[str] | None:
        return _clean_str_list(value)

    @field_validator("years", mode="after")
    @classmethod
    def _validate_years(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        cleaned: list[int] = []
        seen: set[int] = set()
        for yr in value:
            if yr < 1900 or yr > 2100:
                raise ValueError(f"Filter year must be between 1900 and 2100, got {yr}.")
            if yr not in seen:
                seen.add(yr)
                cleaned.append(yr)
        return cleaned or None

    @field_validator("document_types", mode="after")
    @classmethod
    def _dedupe_doc_types(cls, value: list[DocumentType] | None) -> list[DocumentType] | None:
        if value is None:
            return None
        deduped = list(dict.fromkeys(value))
        return deduped or None

    @field_validator("commercial_statuses", mode="after")
    @classmethod
    def _dedupe_comm_statuses(
        cls, value: list[CommercialStatus] | None
    ) -> list[CommercialStatus] | None:
        if value is None:
            return None
        deduped = list(dict.fromkeys(value))
        return deduped or None

    @field_validator("filename_contains", mode="before")
    @classmethod
    def _normalize_filename(cls, value: object) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value  # type: ignore[return-value]

    def is_empty(self) -> bool:
        """Return True when no filter criteria are active."""
        return (
            self.courts is None
            and self.years is None
            and self.benches is None
            and self.document_types is None
            and self.commercial_statuses is None
            and self.filename_contains is None
        )

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize active filter values cleanly for response telemetry."""
        return {
            "courts": self.courts,
            "years": self.years,
            "benches": self.benches,
            "document_types": [dt.value for dt in self.document_types]
            if self.document_types
            else None,
            "commercial_statuses": [cs.value for cs in self.commercial_statuses]
            if self.commercial_statuses
            else None,
            "filename_contains": self.filename_contains,
        }


@dataclass(frozen=True)
class IndexStatusInfo:
    """Health and staleness snapshot for a persisted BM25 or FAISS index."""

    index_type: Literal["bm25", "faiss"]
    status: Literal["ready", "missing", "stale"]
    reason: str
    index_version: str | None
    passage_count: int | None
    db_passage_count: int
    manifest_checksum: str | None
    db_corpus_checksum: str
    embedding_provider: str | None = None
    embedding_model: str | None = None
    embedding_dim: int | None = None
    created_at: str | None = None


@dataclass(frozen=True)
class RetrievalResultItem:
    """Hydrated retrieval result with document/page provenance and branch scores."""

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
    evidence_classification: ClassifiedEvidence | None = None


@dataclass(frozen=True)
class RetrievalResponseData:
    """Full retrieval output including timing and active index metadata."""

    query: str
    mode: RetrievalMode
    top_k: int
    timing_ms: float
    index_metadata: dict[str, object]
    results: list[RetrievalResultItem]
    filters: SearchFilters | None = None
    issue_profile: LegalIssueProfile | None = None
    statutory_context_results: list[RetrievalResultItem] = field(default_factory=list)
