"""Google Gemini embedding provider using the official google-genai SDK."""

import logging
import random
import re
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.retrieval.embeddings.base import (
    EmbeddingConfigError,
    EmbeddingProvider,
    EmbeddingProviderError,
    EmbeddingQuotaError,
    validate_and_normalize_vector,
)

logger = logging.getLogger(__name__)

_RETRY_MSG_RE = re.compile(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*s?\s*$", re.IGNORECASE)


def _sanitize_message(message: str, api_key: str) -> str:
    if api_key and api_key in message:
        return message.replace(api_key, "[REDACTED]")
    return message


def _is_non_retryable_quota(message: str) -> bool:
    upper = message.upper()
    return (
        "LIMIT: 0" in upper
        or "PERDAY" in upper
        or "PER_DAY" in upper
        or "PER DAY" in upper
        or "DAILY LIMIT" in upper
        or "EMBED_CONTENT_FREE_TIER_REQUESTS" in upper
    )


def extract_retry_delay_seconds(exc: Exception) -> float | None:
    """Extract server-provided retry delay (in seconds) from a Gemini APIError if present."""
    # 1. HTTP Retry-After header
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after:
            match = _DURATION_RE.match(str(retry_after))
            if match:
                return float(match.group(1))

    # 2. Structured Google RPC RetryInfo in exc.details
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        err_obj = details.get("error") if isinstance(details.get("error"), dict) else details
        detail_list = err_obj.get("details") if isinstance(err_obj, dict) else None
        if isinstance(detail_list, list):
            for entry in detail_list:
                if isinstance(entry, dict) and "retryDelay" in entry:
                    match = _DURATION_RE.match(str(entry["retryDelay"]))
                    if match:
                        return float(match.group(1))

    # 3. Fallback regex on error message text
    msg = str(getattr(exc, "message", None) or exc)
    msg_match = _RETRY_MSG_RE.search(msg)
    if msg_match:
        return float(msg_match.group(1))

    return None


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Gemini Developer API embedding client (`gemini-embedding-001`, 768 dims)."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        dimensions: int = 768,
        batch_size: int = 4,
        max_retries: int = 5,
        retry_backoff_seconds: float = 2.0,
        rate_limit_min_delay_seconds: float = 15.0,
        max_retry_delay_seconds: float = 120.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
        client: Any | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise EmbeddingConfigError(
                "Gemini API key is missing. Set GEMINI_API_KEY (or EMBEDDING_API_KEY) in backend/.env."
            )
        if dimensions <= 0:
            raise EmbeddingConfigError(f"EMBEDDING_DIM must be positive, got {dimensions}.")
        if batch_size <= 0:
            raise EmbeddingConfigError(f"batch_size must be positive, got {batch_size}.")
        if max_retries <= 0:
            raise EmbeddingConfigError(f"max_retries must be positive, got {max_retries}.")

        self._api_key = api_key.strip()
        self._model_name = model_name.strip()
        self._dimensions = dimensions
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._retry_backoff_seconds = retry_backoff_seconds
        self._rate_limit_min_delay_seconds = rate_limit_min_delay_seconds
        self._max_retry_delay_seconds = max_retry_delay_seconds
        self._sleep_fn = sleep_fn
        self._jitter_fn = jitter_fn
        self._client = client if client is not None else genai.Client(api_key=self._api_key)

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        for idx, text in enumerate(texts):
            if not text or not text.strip():
                raise EmbeddingProviderError(f"Cannot embed empty passage text at index {idx}.")

        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            batch_vecs = self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT")
            vectors.extend(batch_vecs)
        return vectors

    def embed_query(self, text: str) -> np.ndarray:
        cleaned = (text or "").strip()
        if not cleaned:
            raise EmbeddingProviderError("Query text cannot be empty.")
        vectors = self._embed_batch([cleaned], task_type="RETRIEVAL_QUERY")
        return vectors[0]

    def _compute_backoff_delay(
        self,
        *,
        attempt: int,
        is_rate_limit: bool,
        server_delay: float | None,
    ) -> float:
        exp_delay = self._retry_backoff_seconds * (2 ** (attempt - 1))
        if is_rate_limit:
            base = max(exp_delay, self._rate_limit_min_delay_seconds)
            if server_delay is not None and server_delay > 0:
                base = max(base, server_delay)
        else:
            base = exp_delay

        jitter = max(0.0, float(self._jitter_fn(0.5, 2.5)))
        return min(self._max_retry_delay_seconds, base + jitter)

    def _embed_batch(self, contents: list[str], *, task_type: str) -> list[np.ndarray]:
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._dimensions,
        )

        last_exc: Exception | None = None
        last_was_quota = False

        for attempt in range(1, self._max_retries + 1):
            try:
                response = self._client.models.embed_content(
                    model=self._model_name,
                    contents=contents,  # type: ignore[arg-type]
                    config=config,
                )
                embeddings = getattr(response, "embeddings", None) or []
                if len(embeddings) != len(contents):
                    raise EmbeddingProviderError(
                        f"Gemini returned {len(embeddings)} embeddings for {len(contents)} inputs."
                    )
                return [
                    validate_and_normalize_vector(
                        getattr(emb, "values", []) or [],
                        self._dimensions,
                    )
                    for emb in embeddings
                ]
            except genai_errors.APIError as exc:
                status_code = getattr(exc, "code", None)
                msg = _sanitize_message(str(getattr(exc, "message", None) or exc), self._api_key)
                is_rate_limit = (
                    status_code == 429
                    or "RESOURCE_EXHAUSTED" in msg.upper()
                    or "QUOTA" in msg.upper()
                )

                if is_rate_limit:
                    last_exc = exc
                    last_was_quota = True
                    server_delay = extract_retry_delay_seconds(exc)
                    if (
                        _is_non_retryable_quota(msg)
                        or (server_delay is not None and server_delay > self._max_retry_delay_seconds)
                        or attempt == self._max_retries
                    ):
                        raise EmbeddingQuotaError(
                            f"Gemini embedding quota/rate limit error (HTTP {status_code}): {msg}"
                        ) from exc
                    wait_seconds = self._compute_backoff_delay(
                        attempt=attempt,
                        is_rate_limit=True,
                        server_delay=server_delay,
                    )
                    logger.warning(
                        "Gemini embedding rate limit hit (HTTP %s, attempt %d/%d). "
                        "Waiting %.2fs before retry (server_delay=%s): %s",
                        status_code,
                        attempt,
                        self._max_retries,
                        wait_seconds,
                        server_delay,
                        msg,
                    )
                    self._sleep_fn(wait_seconds)
                    continue

                if status_code in (400, 401, 403, 404):
                    raise EmbeddingProviderError(
                        f"Gemini embedding request rejected (HTTP {status_code}): {msg}"
                    ) from exc

                last_exc = exc
                last_was_quota = False
                logger.warning(
                    "Transient Gemini embedding error (attempt %d/%d, code=%s): %s",
                    attempt,
                    self._max_retries,
                    status_code,
                    msg,
                )
            except EmbeddingProviderError:
                raise
            except Exception as exc:
                last_exc = exc
                last_was_quota = False
                msg = _sanitize_message(str(exc), self._api_key)
                logger.warning(
                    "Unexpected Gemini embedding error (attempt %d/%d): %s",
                    attempt,
                    self._max_retries,
                    msg,
                )

            if attempt < self._max_retries:
                wait_seconds = self._compute_backoff_delay(
                    attempt=attempt,
                    is_rate_limit=False,
                    server_delay=None,
                )
                self._sleep_fn(wait_seconds)

        safe_msg = _sanitize_message(str(last_exc), self._api_key) if last_exc else "Unknown error"
        if last_was_quota:
            raise EmbeddingQuotaError(
                f"Gemini embedding quota/rate limit persisted after {self._max_retries} attempts: {safe_msg}"
            )
        raise EmbeddingProviderError(
            f"Gemini embedding request failed after {self._max_retries} attempts: {safe_msg}"
        )
