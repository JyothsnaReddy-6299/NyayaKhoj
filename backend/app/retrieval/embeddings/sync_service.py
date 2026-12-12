"""Synchronizes PostgreSQL passage_embeddings with missing or changed passages."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from app.db.repositories import PassageEmbeddingRepository, PassageRepository
from app.retrieval.embeddings.base import (
    EmbeddingError,
    EmbeddingProvider,
    EmbeddingQuotaError,
    validate_and_normalize_vector,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmbeddingSyncSummary:
    """Summary of an embedding generation/sync run."""

    provider: str
    model: str
    dimensions: int
    total_passages: int
    reused_count: int
    embedded_count: int
    failed_count: int


class EmbeddingSyncService:
    """Generates and stores missing/stale passage embeddings incrementally in PostgreSQL."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        provider: EmbeddingProvider,
        *,
        batch_size: int = 4,
        inter_batch_delay_seconds: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if inter_batch_delay_seconds < 0:
            raise ValueError(
                f"inter_batch_delay_seconds must be non-negative, got {inter_batch_delay_seconds}."
            )
        self._session_factory = session_factory
        self._provider = provider
        self._batch_size = batch_size
        self._inter_batch_delay_seconds = inter_batch_delay_seconds
        self._sleep_fn = sleep_fn

    def sync_missing_embeddings(self) -> EmbeddingSyncSummary:
        """Embed only passages missing a matching (passage_id, content_hash, config) row.

        Each batch is committed immediately so partial progress is preserved if quota
        is exhausted mid-run. Existing valid embeddings are never overwritten or reused
        across mismatched content hashes or configurations.
        """
        provider_name = self._provider.provider_name
        model_name = self._provider.model_name
        dimensions = self._provider.dimensions

        with self._session_factory() as session:
            passage_repo = PassageRepository(session)
            emb_repo = PassageEmbeddingRepository(session)

            passages = passage_repo.list_all_ordered()
            existing_map = emb_repo.get_existing_key_map(
                provider=provider_name,
                model=model_name,
                dimensions=dimensions,
            )

        missing = [p for p in passages if (p.id, p.content_hash) not in existing_map]
        reused_count = len(passages) - len(missing)
        embedded_count = 0

        total_batches = (len(missing) + self._batch_size - 1) // self._batch_size

        for batch_idx, start in enumerate(range(0, len(missing), self._batch_size)):
            batch = missing[start : start + self._batch_size]
            texts = [p.content for p in batch]

            try:
                vectors = self._provider.embed_documents(texts)
            except EmbeddingQuotaError as exc:
                remaining = len(missing) - embedded_count
                raise EmbeddingQuotaError(
                    f"{exc} (Progress saved: reused={reused_count}, "
                    f"newly_persisted={embedded_count}, remaining={remaining}. "
                    "Re-run safely to resume.)"
                ) from exc
            except EmbeddingError as exc:
                remaining = len(missing) - embedded_count
                raise type(exc)(
                    f"{exc} (Progress saved: reused={reused_count}, "
                    f"newly_persisted={embedded_count}, remaining={remaining}.)"
                ) from exc

            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Provider returned {len(vectors)} vectors for batch of {len(batch)} passages."
                )

            with self._session_factory() as session:
                emb_repo = PassageEmbeddingRepository(session)
                current_existing = emb_repo.get_existing_key_map(
                    provider=provider_name,
                    model=model_name,
                    dimensions=dimensions,
                )
                for passage, raw_vec in zip(batch, vectors, strict=True):
                    if (passage.id, passage.content_hash) in current_existing:
                        reused_count += 1
                        continue
                    normalized = validate_and_normalize_vector(raw_vec, dimensions)
                    emb_repo.create_embedding(
                        passage_id=passage.id,
                        content_hash=passage.content_hash,
                        provider=provider_name,
                        model=model_name,
                        dimensions=dimensions,
                        vector_data=normalized.astype("<f4", copy=False).tobytes(),
                    )
                    embedded_count += 1
                session.commit()

            logger.info(
                "Embedded batch %d/%d (%d/%d newly persisted, %d reused).",
                batch_idx + 1,
                total_batches,
                embedded_count,
                len(missing),
                reused_count,
            )

            if batch_idx + 1 < total_batches and self._inter_batch_delay_seconds > 0:
                self._sleep_fn(self._inter_batch_delay_seconds)

        return EmbeddingSyncSummary(
            provider=provider_name,
            model=model_name,
            dimensions=dimensions,
            total_passages=len(passages),
            reused_count=reused_count,
            embedded_count=embedded_count,
            failed_count=0,
        )
