"""Pydantic schemas for grounded legal QA input, LLM output, and verified citations."""

import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.retrieval.schemas import SearchFilters

ConfidenceLevel = Literal["low", "medium", "high"]
RetrievalMode = Literal["bm25", "semantic", "hybrid"]


class EvidencePassage(BaseModel):
    """Authoritative retrieved passage metadata supplied to prompt builder and validator."""

    evidence_id: str
    passage_id: int
    document_id: uuid.UUID
    original_filename: str
    local_filename: str
    court: str | None
    year: int | None
    bench: str | None
    document_type: str
    commercial_status: str
    physical_page_numbers: list[int]
    passage_text: str
    evidence_role: str | None = None
    evidence_function: str | None = None
    statement_type: str | None = None
    role_justification: str | None = None


class LLMCitationCandidate(BaseModel):
    """Citation claim emitted by the LLM (must be deterministically verified)."""

    citation_id: str = Field(..., min_length=1, max_length=32)
    supporting_excerpt: str = Field(..., min_length=1)
    page_numbers: list[int] | None = Field(default=None)


class LLMRawAnswer(BaseModel):
    """Structured JSON schema expected from Groq."""

    answer: str = Field(default="")
    key_points: list[str] = Field(default_factory=list)
    reasoning_summary: str = Field(default="")
    citations: list[LLMCitationCandidate] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel = Field(default="low")
    abstained: bool = Field(default=False)

    @field_validator("key_points", "citations", "limitations", mode="before")
    @classmethod
    def _none_list_to_empty(cls, value: object) -> object:
        return [] if value is None else value

    @field_validator("answer", "reasoning_summary", mode="before")
    @classmethod
    def _none_str_to_empty(cls, value: object) -> object:
        return "" if value is None else value

    @model_validator(mode="after")
    def _require_answer_unless_abstained(self) -> "LLMRawAnswer":
        if not self.abstained and not self.answer.strip():
            raise ValueError("Non-abstained response must include a non-empty answer.")
        if self.abstained and not self.answer.strip():
            self.answer = (
                "Insufficient evidence in the retrieved passages to answer this question."
            )
        return self


class VerifiedCitation(BaseModel):
    """Deterministically verified citation anchored to PostgreSQL and physical PDF pages."""

    citation_id: str
    passage_id: int
    document_id: uuid.UUID
    original_filename: str
    court: str | None
    year: int | None
    physical_page_numbers: list[int]
    supporting_excerpt: str


class CitationValidationResult(BaseModel):
    """Outcome of deterministic citation validation and abstention enforcement."""

    abstained: bool
    answer: str
    key_points: list[str]
    reasoning_summary: str
    citations: list[VerifiedCitation]
    limitations: list[str]
    confidence: ConfidenceLevel
    rejected_reasons: list[str] = Field(default_factory=list)


class GroundedQAResult(BaseModel):
    """Complete verified QA result returned by QAService."""

    session_id: uuid.UUID
    turn_id: uuid.UUID
    question: str
    answer: str
    key_points: list[str]
    reasoning_summary: str
    citations: list[VerifiedCitation]
    limitations: list[str]
    confidence: ConfidenceLevel
    abstained: bool
    retrieval_mode: RetrievalMode
    fallback_used: bool = False
    retrieval_notice: str | None = None
    model_name: str
    passages_supplied: int
    latency_ms: int
    filters: SearchFilters | None = None
    issue_profile: dict[str, object] | None = None
    evidence_summary: dict[str, int] | None = None
