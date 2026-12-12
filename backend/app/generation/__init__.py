"""Grounded legal QA generation package."""

from app.generation.citation_verifier import validate_and_ground_answer
from app.generation.exceptions import (
    GenerationError,
    GroqConfigError,
    GroqRateLimitError,
    GroqUpstreamError,
    MalformedModelOutputError,
)
from app.generation.groq_client import GroqAnswerClient, create_groq_client
from app.generation.qa_service import QAService
from app.generation.schemas import (
    GroundedQAResult,
    LLMCitationCandidate,
    LLMRawAnswer,
    VerifiedCitation,
)

__all__ = [
    "GenerationError",
    "GroqAnswerClient",
    "GroqConfigError",
    "GroqRateLimitError",
    "GroqUpstreamError",
    "GroundedQAResult",
    "LLMCitationCandidate",
    "LLMRawAnswer",
    "MalformedModelOutputError",
    "QAService",
    "VerifiedCitation",
    "create_groq_client",
    "validate_and_ground_answer",
]
