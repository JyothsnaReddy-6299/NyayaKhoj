"""Hybrid retrieval service combining BM25, FAISS semantic search, and RRF."""

import time
from collections.abc import Callable
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.repositories import PassageRepository
from app.retrieval.bm25_index import BM25IndexManager
from app.retrieval.embeddings.base import EmbeddingProvider
from app.retrieval.embeddings.factory import create_embedding_provider
from app.retrieval.faiss_index import FaissIndexManager
from app.retrieval.schemas import (
    RetrievalMode,
    RetrievalResponseData,
    RetrievalResultItem,
    SearchFilters,
)


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    *,
    k: int = 60,
) -> list[tuple[int, float]]:
    """Fuse multiple 1-based rankings via RRF_score(p) = sum(1 / (k + rank_i(p)))."""
    if k <= 0:
        raise ValueError(f"RRF constant k must be positive, got {k}.")

    scores: dict[int, float] = {}
    best_rank: dict[int, int] = {}

    for ranking in ranked_lists:
        for zero_idx, passage_id in enumerate(ranking):
            rank = zero_idx + 1
            scores[passage_id] = scores.get(passage_id, 0.0) + (1.0 / (k + rank))
            if passage_id not in best_rank or rank < best_rank[passage_id]:
                best_rank[passage_id] = rank

    ordered = sorted(
        scores.items(),
        key=lambda item: (-item[1], best_rank[item[0]], item[0]),
    )
    return ordered


class HybridRetriever:
    """Executes BM25, semantic, or RRF hybrid search and hydrates PostgreSQL provenance."""

    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: sessionmaker[Session],
        bm25_manager: BM25IndexManager,
        faiss_manager: FaissIndexManager,
        embedding_provider_factory: Callable[[Settings], EmbeddingProvider] = create_embedding_provider,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._bm25 = bm25_manager
        self._faiss = faiss_manager
        self._embedding_provider_factory = embedding_provider_factory

    def search(
        self,
        *,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        filters: SearchFilters | None = None,
    ) -> RetrievalResponseData:
        """Execute search in 'bm25', 'semantic', or 'hybrid' mode with pre-ranking filters."""
        started = time.perf_counter()
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query must not be blank.")

        active_filters = filters if (filters is not None and not filters.is_empty()) else None
        allowed_passage_ids: set[int] | None = None
        index_metadata: dict[str, Any] = {}

        if active_filters is not None:
            with self._session_factory() as session:
                allowed_passage_ids = PassageRepository(session).resolve_filtered_passage_ids(
                    active_filters
                )
            index_metadata["filters_applied"] = active_filters.to_metadata_dict()
            index_metadata["eligible_passage_count"] = (
                len(allowed_passage_ids) if allowed_passage_ids is not None else None
            )

            # Empty eligible set returns 0 results without calling Gemini embeddings or scoring
            if allowed_passage_ids is not None and len(allowed_passage_ids) == 0:
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                return RetrievalResponseData(
                    query=cleaned_query,
                    mode=mode,
                    top_k=top_k,
                    timing_ms=elapsed_ms,
                    index_metadata=index_metadata,
                    results=[],
                    filters=active_filters,
                )

        bm25_results: list[tuple[int, float]] = []
        semantic_results: list[tuple[int, float]] = []

        candidate_k = max(top_k * 4, 25) if mode == "hybrid" else top_k

        if mode in ("bm25", "hybrid"):
            bm25_results, bm25_manifest = self._bm25.search(
                cleaned_query,
                top_k=candidate_k,
                session_factory=self._session_factory,
                allowed_passage_ids=allowed_passage_ids,
            )
            index_metadata["bm25"] = {
                "index_version": bm25_manifest.get("index_version"),
                "corpus_checksum": bm25_manifest.get("corpus_checksum"),
                "tokenizer_version": bm25_manifest.get("tokenizer_version"),
            }

        if mode in ("semantic", "hybrid"):
            provider = self._embedding_provider_factory(self._settings)
            query_vec = provider.embed_query(cleaned_query)
            semantic_results, faiss_manifest = self._faiss.search(
                query_vec,
                top_k=candidate_k,
                session_factory=self._session_factory,
                expected_provider=provider.provider_name,
                expected_model=provider.model_name,
                expected_dim=provider.dimensions,
                allowed_passage_ids=allowed_passage_ids,
            )
            index_metadata["faiss"] = {
                "index_version": faiss_manifest.get("index_version"),
                "corpus_checksum": faiss_manifest.get("corpus_checksum"),
                "embedding_provider": faiss_manifest.get("embedding_provider"),
                "embedding_model": faiss_manifest.get("embedding_model"),
                "embedding_dim": faiss_manifest.get("embedding_dim"),
            }

        bm25_rank_map = {pid: (idx + 1, score) for idx, (pid, score) in enumerate(bm25_results)}
        semantic_rank_map = {pid: (idx + 1, sim) for idx, (pid, sim) in enumerate(semantic_results)}

        if mode == "bm25":
            ordered_ids = [pid for pid, _ in bm25_results[:top_k]]
            rrf_map: dict[int, float | None] = {pid: None for pid in ordered_ids}
        elif mode == "semantic":
            ordered_ids = [pid for pid, _ in semantic_results[:top_k]]
            rrf_map = {pid: None for pid in ordered_ids}
        else:
            rrf_k = self._settings.rrf_k
            index_metadata["rrf_k"] = rrf_k
            fused = reciprocal_rank_fusion(
                [
                    [pid for pid, _ in bm25_results],
                    [pid for pid, _ in semantic_results],
                ],
                k=rrf_k,
            )
            ordered_ids = [pid for pid, _ in fused[:top_k]]
            rrf_map = {pid: score for pid, score in fused[:top_k]}

        with self._session_factory() as session:
            passages_by_id = PassageRepository(session).get_by_ids_with_provenance(ordered_ids)

            hydrated: list[RetrievalResultItem] = []
            for pid in ordered_ids:
                passage = passages_by_id.get(pid)
                if passage is None:
                    raise RuntimeError(
                        f"Indexed passage_id={pid} was not found in PostgreSQL. Rebuild stale indexes."
                    )

                doc = passage.document
                physical_pages = sorted(
                    {span.document_page.page_number for span in passage.page_spans}
                )
                bm25_entry = bm25_rank_map.get(pid)
                sem_entry = semantic_rank_map.get(pid)

                hydrated.append(
                    RetrievalResultItem(
                        passage_id=passage.id,
                        passage_text=passage.content,
                        document_id=doc.id,
                        original_filename=doc.original_filename,
                        local_filename=doc.local_filename,
                        court=doc.court_name,
                        year=doc.year,
                        bench=doc.bench_label or doc.aws_bench,
                        document_type=doc.document_type.value,
                        commercial_status=doc.commercial_status.value,
                        physical_page_numbers=physical_pages,
                        bm25_rank=bm25_entry[0] if bm25_entry else None,
                        bm25_score=bm25_entry[1] if bm25_entry else None,
                        semantic_rank=sem_entry[0] if sem_entry else None,
                        semantic_similarity=sem_entry[1] if sem_entry else None,
                        rrf_score=rrf_map.get(pid),
                    )
                )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return RetrievalResponseData(
            query=cleaned_query,
            mode=mode,
            top_k=top_k,
            timing_ms=elapsed_ms,
            index_metadata=index_metadata,
            results=hydrated,
            filters=active_filters,
        )
