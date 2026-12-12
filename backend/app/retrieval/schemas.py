"""Internal DTOs and schemas for retrieval results and index status."""

import uuid
from dataclasses import dataclass
from typing import Literal

RetrievalMode = Literal["bm25", "semantic", "hybrid"]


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


@dataclass(frozen=True)
class RetrievalResponseData:
    """Full retrieval output including timing and active index metadata."""

    query: str
    mode: RetrievalMode
    top_k: int
    timing_ms: float
    index_metadata: dict[str, object]
    results: list[RetrievalResultItem]
