"""Embedding provider abstractions and Gemini client."""

from app.retrieval.embeddings.base import (
    EmbeddingConfigError,
    EmbeddingError,
    EmbeddingProvider,
    EmbeddingProviderError,
    EmbeddingQuotaError,
    validate_and_normalize_vector,
)
from app.retrieval.embeddings.factory import create_embedding_provider
from app.retrieval.embeddings.gemini import GeminiEmbeddingProvider
from app.retrieval.embeddings.sync_service import EmbeddingSyncService, EmbeddingSyncSummary

__all__ = [
    "EmbeddingConfigError",
    "EmbeddingError",
    "EmbeddingProvider",
    "EmbeddingProviderError",
    "EmbeddingQuotaError",
    "EmbeddingSyncService",
    "EmbeddingSyncSummary",
    "GeminiEmbeddingProvider",
    "create_embedding_provider",
    "validate_and_normalize_vector",
]
