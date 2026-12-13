"""Pydantic schemas and legal definitions for evidence-grounded judicial treatment analysis."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.db.models.enums import TreatmentAnalysisStatus, TreatmentType

TREATMENT_DISCLAIMER = (
    "Judicial treatment classifications are generated using retrieved passage context and "
    "deterministic quotation verification against PostgreSQL source text. They are research "
    "signals only, do not determine binding precedential authority, and remain subject to "
    "human legal review."
)

TREATMENT_CATEGORY_DEFINITIONS: dict[TreatmentType, str] = {
    TreatmentType.FOLLOWED: (
        "The later court adopts or follows the earlier precedent's legal rule or ratio decidendi."
    ),
    TreatmentType.APPLIED: (
        "The later court applies the earlier precedent's principles to the facts or legal issue before it."
    ),
    TreatmentType.AFFIRMED: (
        "The later appellate court explicitly upholds the earlier decision under appeal."
    ),
    TreatmentType.DISTINGUISHED: (
        "The later court explains why the earlier precedent does not govern the present facts or legal issue."
    ),
    TreatmentType.DOUBTED: (
        "The later court expresses doubt regarding the correctness or continuing soundness of the earlier authority."
    ),
    TreatmentType.QUESTIONED: (
        "The later court questions or criticizes the reasoning or scope of the earlier decision without expressly overruling it."
    ),
    TreatmentType.OVERRULED: (
        "The later court expressly rejects or declares no longer good law the legal rule of the earlier precedent."
    ),
    TreatmentType.REVERSED: (
        "The earlier decision is explicitly overturned in the same case's appellate process."
    ),
    TreatmentType.REFERRED: (
        "The matter or question concerning the precedent is referred to a larger bench or another judicial forum."
    ),
    TreatmentType.CITED_WITHOUT_TREATMENT: (
        "The judgment cites or lists the earlier case without substantively treating its legal reasoning."
    ),
    TreatmentType.UNCLEAR: (
        "Available context or provenance is insufficient or ambiguous to classify judicial treatment reliably."
    ),
}

_TREATMENT_ALIASES: dict[str, TreatmentType] = {
    member.value.lower(): member for member in TreatmentType
}


class LLMTreatmentCandidate(BaseModel):
    """Structured JSON output expected from Groq for one citation occurrence."""

    target_document_id: str = Field(..., min_length=1, max_length=64)
    target_reference_match: bool = Field(default=True)
    treatment_type: TreatmentType = Field(default=TreatmentType.UNCLEAR)
    evidence_quotation: str = Field(default="")
    page_numbers: list[int] | None = Field(default=None)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    rationale: str = Field(default="")

    @field_validator("treatment_type", mode="before")
    @classmethod
    def _normalize_treatment_type(cls, value: object) -> TreatmentType:
        if isinstance(value, TreatmentType):
            return value
        if isinstance(value, str):
            key = value.strip().replace("-", "_").replace(" ", "_").lower()
            if key in _TREATMENT_ALIASES:
                return _TREATMENT_ALIASES[key]
        raise ValueError(f"Unsupported treatment_type value: {value!r}")

    @field_validator("evidence_quotation", "rationale", mode="before")
    @classmethod
    def _none_str_to_empty(cls, value: object) -> object:
        return "" if value is None else value


class TreatmentVerificationResult(BaseModel):
    """Deterministic validation outcome before exposing or storing treatment output."""

    verified: bool
    treatment_type: TreatmentType
    analysis_status: TreatmentAnalysisStatus
    evidence_quotation: str | None = None
    page_numbers: list[int] = Field(default_factory=list)
    confidence: float | None = None
    rationale: str
    rejection_reason: str | None = None


class TreatmentOccurrenceRecord(BaseModel):
    """API response schema for one occurrence-level judicial treatment record."""

    treatment_id: uuid.UUID
    extracted_citation_id: uuid.UUID
    citation_edge_id: uuid.UUID | None = None
    source_document_id: uuid.UUID
    source_filename: str | None = None
    source_case_title: str | None = None
    target_document_id: uuid.UUID
    target_filename: str | None = None
    target_case_title: str | None = None
    original_citation_text: str | None = None
    normalized_citation: str | None = None
    cited_case_title: str | None = None
    source_passage_id: int | None = None
    source_page_numbers: list[int] = Field(default_factory=list)
    treatment_type: TreatmentType
    analysis_status: TreatmentAnalysisStatus
    evidence_quotation: str | None = None
    rationale: str | None = None
    confidence: float | None = None
    verification_passed: bool
    rejection_reason: str | None = None
    error_detail: str | None = None
    model_provider: str | None = None
    model_name: str | None = None
    analyzed_at: datetime | None = None


class EdgeTreatmentSummary(BaseModel):
    """Aggregated treatment summary across occurrences of a citation edge without collapsing mixed contexts."""

    edge_id: uuid.UUID
    source_document_id: uuid.UUID
    target_document_id: uuid.UUID
    total_resolved_occurrences: int
    verified_occurrence_count: int
    insufficient_evidence_count: int
    failed_count: int
    pending_count: int
    treatment_breakdown: dict[str, int] = Field(default_factory=dict)
    verified_treatments: list[str] = Field(default_factory=list)
    has_multiple_treatments: bool = False
    dominant_treatment: TreatmentType | None = None
    analysis_coverage: str


class TreatmentRunSummary(BaseModel):
    """Batch execution summary for triggered or resumed treatment analysis."""

    dry_run: bool = False
    candidates_scanned: int
    analyzed_count: int
    verified_completed_count: int
    insufficient_evidence_count: int
    failed_count: int
    skipped_existing_count: int
    remaining_pending_count: int
    stopped_due_to_rate_limit: bool = False
    processed_treatment_ids: list[uuid.UUID] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    disclaimer: str = TREATMENT_DISCLAIMER
