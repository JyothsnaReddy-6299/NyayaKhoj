"""Grounded legal question-answering endpoint (POST /api/v1/qa)."""

import inspect
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import SQLAlchemyError

from app.api.deps import get_qa_service
from app.db.session import DatabaseNotConfiguredError
from app.generation.exceptions import (
    GroqConfigError,
    GroqRateLimitError,
    GroqUpstreamError,
    MalformedModelOutputError,
)
from app.generation.qa_service import QAService
from app.generation.schemas import ConfidenceLevel, RetrievalMode, VerifiedCitation
from app.retrieval.embeddings.base import (
    EmbeddingConfigError,
    EmbeddingProviderError,
    EmbeddingQuotaError,
)
from app.retrieval.exceptions import IndexMissingError, IndexStaleError
from app.retrieval.schemas import SearchFilters

router = APIRouter(tags=["qa"])


class QARequest(BaseModel):
    """Request payload for POST /api/v1/qa."""

    question: str = Field(..., min_length=3, max_length=1000)
    retrieval_mode: RetrievalMode = Field(default="hybrid")
    top_k: int = Field(default=3, ge=1, le=10)
    allow_bm25_fallback: bool = Field(
        default=False,
        description="Explicitly permit falling back to BM25-only if hybrid/FAISS is unavailable.",
    )
    session_id: uuid.UUID | None = Field(default=None)
    filters: SearchFilters | None = Field(default=None)
    issue_aware: bool = Field(default=True)

    @field_validator("question")
    @classmethod
    def _validate_non_blank_question(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 3:
            raise ValueError("Question must contain at least 3 non-whitespace characters.")
        return stripped


class QAResponse(BaseModel):
    """Structured evidence-grounded QA response."""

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
    session_id: uuid.UUID
    turn_id: uuid.UUID
    filters: SearchFilters | None = None
    issue_profile: dict[str, object] | None = None
    evidence_summary: dict[str, int] | None = None


@router.post("/qa", response_model=QAResponse, summary="Ask a grounded legal research question")
def ask_legal_question(
    payload: QARequest,
    qa_service: QAService = Depends(get_qa_service),
) -> QAResponse:
    """Retrieve relevant passages and generate an evidence-grounded, citation-verified answer."""
    try:
        qa_kwargs: dict[str, Any] = {
            "question": payload.question,
            "retrieval_mode": payload.retrieval_mode,
            "top_k": payload.top_k,
            "allow_bm25_fallback": payload.allow_bm25_fallback,
            "session_id": payload.session_id,
            "filters": payload.filters,
        }
        try:
            sig = inspect.signature(qa_service.answer_question)
            if "issue_aware" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                qa_kwargs["issue_aware"] = payload.issue_aware
        except (TypeError, ValueError):
            pass
        result = qa_service.answer_question(**qa_kwargs)
    except DatabaseNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable during legal QA execution.",
        ) from exc
    except (IndexMissingError, EmbeddingConfigError, GroqConfigError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except IndexStaleError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (EmbeddingQuotaError, GroqRateLimitError) as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except (EmbeddingProviderError, GroqUpstreamError, MalformedModelOutputError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return QAResponse(
        question=result.question,
        answer=result.answer,
        key_points=result.key_points,
        reasoning_summary=result.reasoning_summary,
        citations=result.citations,
        limitations=result.limitations,
        confidence=result.confidence,
        abstained=result.abstained,
        retrieval_mode=result.retrieval_mode,
        fallback_used=result.fallback_used,
        retrieval_notice=result.retrieval_notice,
        model_name=result.model_name,
        passages_supplied=result.passages_supplied,
        latency_ms=result.latency_ms,
        session_id=result.session_id,
        turn_id=result.turn_id,
        filters=result.filters,
        issue_profile=result.issue_profile,
        evidence_summary=result.evidence_summary,
    )
