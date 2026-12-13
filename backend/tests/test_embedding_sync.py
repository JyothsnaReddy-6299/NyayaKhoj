"""Minimal unit tests for Gemini 429 retry/backoff and incremental embedding reuse."""

from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import errors as genai_errors

from app.retrieval.embeddings.base import EmbeddingProvider, EmbeddingQuotaError
from app.retrieval.embeddings.gemini import (
    GeminiEmbeddingProvider,
    extract_retry_delay_seconds,
)
from app.retrieval.embeddings.sync_service import EmbeddingSyncService


def test_extract_retry_delay_parses_retry_info_header_and_message() -> None:
    err_details = genai_errors.APIError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "Quota exceeded.",
                "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "38s"}],
            }
        },
    )
    assert extract_retry_delay_seconds(err_details) == 38.0

    fake_resp = SimpleNamespace(headers={"Retry-After": "25"})
    err_header = genai_errors.APIError(429, {"error": {"message": "Too many requests"}}, fake_resp)
    assert extract_retry_delay_seconds(err_header) == 25.0

    err_msg = genai_errors.APIError(
        429,
        {"error": {"message": "Quota exceeded for metric embed_content_free_tier_tokens. Please retry in 41.25s."}},
    )
    assert extract_retry_delay_seconds(err_msg) == 41.25


def test_gemini_provider_respects_server_retry_delay_plus_jitter_and_batch_size_4() -> None:
    sleep_calls: list[float] = []
    call_batches: list[list[str]] = []

    rate_limit_err = genai_errors.APIError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "embed_content_free_tier_tokens limit 30000 exceeded. Please retry in 24s.",
            }
        },
    )

    class FakeModels:
        def __init__(self) -> None:
            self.calls = 0

        def embed_content(self, *, model, contents, config):
            self.calls += 1
            call_batches.append(list(contents))
            if self.calls == 1:
                raise rate_limit_err
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0, 0.0]) for _ in contents]
            )

    fake_client = SimpleNamespace(models=FakeModels())
    provider = GeminiEmbeddingProvider(
        api_key="test-key",
        model_name="gemini-embedding-001",
        dimensions=4,
        batch_size=4,
        max_retries=3,
        sleep_fn=sleep_calls.append,
        jitter_fn=lambda a, b: 1.5,
        client=fake_client,
    )

    vectors = provider.embed_documents(["p1", "p2", "p3", "p4", "p5"])
    assert len(vectors) == 5
    # Batch size 4 -> first batch of 4 (retried once), second batch of 1
    assert [len(b) for b in call_batches] == [4, 4, 1]
    assert len(sleep_calls) == 1
    assert sleep_calls[0] >= 25.5  # 24s server delay + 1.5s jitter


def test_gemini_provider_does_not_retry_hard_zero_or_daily_quota() -> None:
    sleep_calls: list[float] = []

    class HardQuotaModels:
        def __init__(self) -> None:
            self.calls = 0

        def embed_content(self, *, model, contents, config):
            self.calls += 1
            raise genai_errors.APIError(
                429,
                {
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "Quota exceeded: limit: 0 PerDay.",
                    }
                },
            )

    fake_models = HardQuotaModels()
    provider = GeminiEmbeddingProvider(
        api_key="test-key",
        dimensions=4,
        max_retries=4,
        sleep_fn=sleep_calls.append,
        client=SimpleNamespace(models=fake_models),
    )

    with pytest.raises(EmbeddingQuotaError):
        provider.embed_query("test query")
    assert fake_models.calls == 1
    assert sleep_calls == []


def test_gemini_provider_does_not_retry_prolonged_daily_request_limit() -> None:
    sleep_calls: list[float] = []

    class DailyRequestLimitModels:
        def __init__(self) -> None:
            self.calls = 0

        def embed_content(self, *, model, contents, config):
            self.calls += 1
            raise genai_errors.APIError(
                429,
                {
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": (
                            "Quota exceeded for metric: embed_content_free_tier_requests, limit: 1000. "
                            "Embed content requests per day limit exceeded on Free Tier."
                        ),
                        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "14012s"}],
                    }
                },
            )

    fake_models = DailyRequestLimitModels()
    provider = GeminiEmbeddingProvider(
        api_key="test-key",
        dimensions=4,
        max_retries=5,
        max_retry_delay_seconds=120.0,
        sleep_fn=sleep_calls.append,
        client=SimpleNamespace(models=fake_models),
    )

    with pytest.raises(EmbeddingQuotaError):
        provider.embed_documents(["p1", "p2"])
    assert fake_models.calls == 1
    assert sleep_calls == []


def test_sync_service_persists_incrementally_and_reuses_existing_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passages = [
        SimpleNamespace(id=1, content="passage 1", content_hash="h1"),
        SimpleNamespace(id=2, content="passage 2", content_hash="h2"),
        SimpleNamespace(id=3, content="passage 3", content_hash="h3"),
        SimpleNamespace(id=4, content="passage 4", content_hash="h4"),
        SimpleNamespace(id=5, content="passage 5", content_hash="h5"),
        SimpleNamespace(id=6, content="passage 6", content_hash="h6"),
    ]
    # Passage 1 already exists with matching content_hash -> must be reused
    committed_store: dict[tuple[int, str], bytes] = {
        (1, "h1"): np.array([1.0, 0.0, 0.0, 0.0], dtype="<f4").tobytes()
    }
    staged_writes: list[tuple[int, str, bytes]] = []

    class FakeSession:
        def __enter__(self):
            staged_writes.clear()
            return self

        def __exit__(self, exc_type, exc, tb):
            if exc_type is not None:
                staged_writes.clear()

        def commit(self) -> None:
            for pid, chash, vec in staged_writes:
                committed_store[(pid, chash)] = vec
            staged_writes.clear()

    class FakePassageRepo:
        def __init__(self, session) -> None:
            pass

        def list_all_ordered(self):
            return list(passages)

    class FakeEmbeddingRepo:
        def __init__(self, session) -> None:
            pass

        def get_existing_key_map(self, *, provider, model, dimensions):
            return {
                key: SimpleNamespace(passage_id=key[0], content_hash=key[1], vector_data=val)
                for key, val in committed_store.items()
            }

        def create_embedding(self, *, passage_id, content_hash, provider, model, dimensions, vector_data):
            staged_writes.append((passage_id, content_hash, vector_data))

    monkeypatch.setattr("app.retrieval.embeddings.sync_service.PassageRepository", FakePassageRepo)
    monkeypatch.setattr("app.retrieval.embeddings.sync_service.PassageEmbeddingRepository", FakeEmbeddingRepo)

    class FlakyBatchProvider(EmbeddingProvider):
        def __init__(self) -> None:
            self.calls = 0
            self.embedded_texts: list[str] = []

        @property
        def provider_name(self) -> str:
            return "gemini"

        @property
        def model_name(self) -> str:
            return "gemini-embedding-001"

        @property
        def dimensions(self) -> int:
            return 4

        def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
            self.calls += 1
            # Fail on 2nd batch (passage 6) during first sync run
            if self.calls == 2:
                raise EmbeddingQuotaError("HTTP 429 TPM exceeded")
            self.embedded_texts.extend(texts)
            return [np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32) for _ in texts]

        def embed_query(self, text: str) -> np.ndarray:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    provider = FlakyBatchProvider()
    service = EmbeddingSyncService(
        FakeSession,  # type: ignore[arg-type]
        provider,
        batch_size=4,
        inter_batch_delay_seconds=0.5,
        sleep_fn=lambda _: None,
    )

    # First run: batch 1 (passages 2,3,4,5) commits; batch 2 (passage 6) fails
    with pytest.raises(EmbeddingQuotaError, match="newly_persisted=4, remaining=1"):
        service.sync_missing_embeddings()

    assert set(committed_store.keys()) == {(1, "h1"), (2, "h2"), (3, "h3"), (4, "h4"), (5, "h5")}
    original_p1_bytes = committed_store[(1, "h1")]

    # Second run (resume): passages 1..5 skipped/reused; only passage 6 is embedded
    summary = service.sync_missing_embeddings()
    assert summary.total_passages == 6
    assert summary.reused_count == 5
    assert summary.embedded_count == 1
    assert provider.embedded_texts == ["passage 2", "passage 3", "passage 4", "passage 5", "passage 6"]
    assert committed_store[(1, "h1")] == original_p1_bytes
