"""Abstract embedding provider interface and vector validation helpers."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class EmbeddingError(RuntimeError):
    """Base error for embedding configuration and API failures."""


class EmbeddingConfigError(EmbeddingError):
    """Raised when embedding provider settings or API key are missing/invalid."""


class EmbeddingQuotaError(EmbeddingError):
    """Raised when the embedding provider rejects a request due to quota/rate limits."""


class EmbeddingProviderError(EmbeddingError):
    """Raised on upstream API errors or invalid embedding vector responses."""


def validate_and_normalize_vector(
    values: Sequence[float] | np.ndarray,
    expected_dim: int,
) -> np.ndarray:
    """Validate finiteness/dimensionality and return a unit-normalized float32 vector."""
    if expected_dim <= 0:
        raise EmbeddingConfigError(f"Invalid expected embedding dimension: {expected_dim}")

    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != expected_dim:
        raise EmbeddingProviderError(
            f"Embedding vector dimension mismatch: expected {expected_dim}, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise EmbeddingProviderError("Embedding vector contains NaN or infinite values.")

    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise EmbeddingProviderError("Embedding vector has zero norm and cannot be normalized.")

    normalized = (arr / norm).astype("<f4", copy=False)
    return normalized


class EmbeddingProvider(ABC):
    """Provider-agnostic interface for text embedding generation."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short identifier of the embedding provider (e.g. 'gemini')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the embedding model (e.g. 'gemini-embedding-001')."""

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Expected output vector dimensionality."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        """Generate normalized float32 vectors for document passages."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Generate a normalized float32 vector for a user search query."""
