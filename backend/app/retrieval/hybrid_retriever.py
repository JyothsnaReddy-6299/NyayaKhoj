"""Hybrid retrieval service combining BM25, FAISS semantic search, and RRF."""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.repositories import PassageRepository
from app.retrieval.bm25_index import BM25IndexManager
from app.retrieval.embeddings.base import EmbeddingProvider
from app.retrieval.embeddings.factory import create_embedding_provider
from app.retrieval.evidence_classifier import (
    ClassifiedEvidence,
    EvidenceFunction,
    EvidenceRelevanceLabel,
    calibrate_judgment_evidence_context,
    classify_passage_evidence,
)
from app.retrieval.faiss_index import FaissIndexManager
from app.retrieval.issue_analyzer import LegalIssueProfile, analyze_legal_issue
from app.retrieval.schemas import (
    RetrievalMode,
    RetrievalResponseData,
    RetrievalResultItem,
    SearchFilters,
)

DiversityMode = Literal["adaptive", "fixed_cap"]

_EVIDENCE_TIER_ORDER: tuple[EvidenceRelevanceLabel, ...] = (
    EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
    EvidenceRelevanceLabel.INDIRECTLY_RELEVANT,
    EvidenceRelevanceLabel.STATUTORY_CONTEXT,
    EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE,
    EvidenceRelevanceLabel.INSUFFICIENT_EVIDENCE,
)

_EVIDENCE_TIER_WEIGHT: dict[EvidenceRelevanceLabel, float] = {
    EvidenceRelevanceLabel.DIRECTLY_RELEVANT: 4.0,
    EvidenceRelevanceLabel.INDIRECTLY_RELEVANT: 2.5,
    EvidenceRelevanceLabel.STATUTORY_CONTEXT: 2.0,
    EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE: 1.0,
    EvidenceRelevanceLabel.INSUFFICIENT_EVIDENCE: 0.0,
}

_STATEMENT_QUALITY_BONUS: dict[str, float] = {
    "judicial_holding": 0.12,
    "judicial_observation": 0.08,
    "statutory_quotation": 0.04,
    "factual_background": 0.02,
    "counsel_submission": 0.0,
    "consent_order": 0.0,
}

_REASONING_CUE_RE = re.compile(
    r"\b(?:held|principle|exception|threshold|test|ratio|therefore|moreover|further|"
    r"under\s+section|explanation|rely|relied|distinguish|contrary)\b",
    re.IGNORECASE,
)

_TOKEN_RE = re.compile(r"[a-z0-9]{4,}")
_OVERLAP_STOPWORDS = frozenset(
    {
        "that",
        "this",
        "with",
        "from",
        "have",
        "been",
        "were",
        "which",
        "their",
        "there",
        "where",
        "when",
        "what",
        "will",
        "would",
        "shall",
        "such",
        "also",
        "into",
        "upon",
        "under",
        "section",
        "court",
        "courts",
        "order",
        "case",
        "matter",
        "appellant",
        "respondent",
        "petitioner",
    }
)


@dataclass(frozen=True)
class AdaptiveDiversityConfig:
    """Configurable, bounded parameters governing deterministic adaptive diversity reranking."""

    soft_doc_cap: int = 2
    second_passage_nudge: float = 0.06
    distinct_over_cap_penalty: float = 0.16
    redundant_over_cap_penalty: float = 0.34
    neutral_over_cap_penalty: float = 0.25
    repeat_step_penalty: float = 0.06
    weak_pool_relax_factor: float = 0.40
    min_alternative_strength: float = 0.55
    min_viable_alternatives: int = 2
    max_distinct_jaccard: float = 0.45

    def to_dict(self) -> dict[str, float | int]:
        return {
            "soft_doc_cap": self.soft_doc_cap,
            "second_passage_nudge": self.second_passage_nudge,
            "distinct_over_cap_penalty": self.distinct_over_cap_penalty,
            "redundant_over_cap_penalty": self.redundant_over_cap_penalty,
            "neutral_over_cap_penalty": self.neutral_over_cap_penalty,
            "repeat_step_penalty": self.repeat_step_penalty,
            "weak_pool_relax_factor": self.weak_pool_relax_factor,
            "min_alternative_strength": self.min_alternative_strength,
            "min_viable_alternatives": self.min_viable_alternatives,
            "max_distinct_jaccard": self.max_distinct_jaccard,
        }


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if tok not in _OVERLAP_STOPWORDS
    }


def _jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    union = len(tokens_a | tokens_b)
    return (len(tokens_a & tokens_b) / union) if union > 0 else 0.0


def _compute_retrieval_strengths(candidates: list[RetrievalResultItem]) -> dict[int, float]:
    """Normalize original retrieval scores (RRF/BM25/semantic) + baseline rank into (0, 1]."""
    max_rrf = max((item.rrf_score or 0.0) for item in candidates) if candidates else 0.0
    max_bm25 = max((item.bm25_score or 0.0) for item in candidates) if candidates else 0.0
    max_sim = max(max(item.semantic_similarity or 0.0, 0.0) for item in candidates) if candidates else 0.0

    strengths: dict[int, float] = {}
    for idx, item in enumerate(candidates, start=1):
        b_rank = item.baseline_rank if item.baseline_rank is not None else idx
        rank_strength = 1.0 / (1.0 + max(0, b_rank - 1) * 0.12)

        score_ratio: float | None = None
        if item.rrf_score is not None and max_rrf > 0.0:
            score_ratio = item.rrf_score / max_rrf
        elif item.rrf_score is None and item.bm25_score is not None and max_bm25 > 0.0:
            score_ratio = item.bm25_score / max_bm25
        elif item.rrf_score is None and item.semantic_similarity is not None and max_sim > 0.0:
            score_ratio = max(item.semantic_similarity, 0.0) / max_sim

        if score_ratio is not None:
            strength = 0.60 * score_ratio + 0.40 * rank_strength
        else:
            strength = rank_strength
        strengths[item.passage_id] = round(strength, 6)
    return strengths


def _assess_same_doc_distinctness(
    candidate: RetrievalResultItem,
    prior_doc_items: list[RetrievalResultItem],
    token_cache: dict[int, set[str]],
    *,
    max_distinct_jaccard: float,
) -> tuple[bool, float]:
    """Check whether a candidate adds distinct legal reasoning vs. already selected same-doc passages."""
    if not prior_doc_items:
        return (True, 0.0)

    cand_tokens = token_cache.get(candidate.passage_id)
    if cand_tokens is None:
        cand_tokens = _content_tokens(candidate.passage_text)
        token_cache[candidate.passage_id] = cand_tokens

    max_jaccard = 0.0
    for prev in prior_doc_items:
        prev_tokens = token_cache.get(prev.passage_id)
        if prev_tokens is None:
            prev_tokens = _content_tokens(prev.passage_text)
            token_cache[prev.passage_id] = prev_tokens
        sim = _jaccard_similarity(cand_tokens, prev_tokens)
        if sim > max_jaccard:
            max_jaccard = sim

    if max_jaccard >= max_distinct_jaccard:
        return (False, round(max_jaccard, 4))

    stmt = (
        candidate.evidence_classification.statement_type
        if candidate.evidence_classification is not None
        else "factual_background"
    )
    cand_issue = (
        candidate.evidence_classification.relevant_issue_identified
        if candidate.evidence_classification is not None
        else None
    )
    prior_issues = {
        prev.evidence_classification.relevant_issue_identified
        for prev in prior_doc_items
        if prev.evidence_classification is not None
    }
    prior_pages = {p for prev in prior_doc_items for p in prev.physical_page_numbers}
    new_pages = bool(set(candidate.physical_page_numbers) - prior_pages)
    has_cues = bool(_REASONING_CUE_RE.search(candidate.passage_text))

    is_distinct = (
        stmt in ("judicial_holding", "judicial_observation")
        or (bool(cand_issue) and cand_issue not in prior_issues)
        or (new_pages and has_cues)
    )
    return (is_distinct, round(max_jaccard, 4))


def _select_fixed_cap_evidence(
    candidates: list[RetrievalResultItem],
    *,
    top_k: int,
    max_per_doc: int = 2,
) -> tuple[list[RetrievalResultItem], list[RetrievalResultItem]]:
    """Original fixed per-document cap baseline used for comparative evaluation."""
    if not candidates or top_k <= 0:
        return ([], [])

    def _sort_key(item: RetrievalResultItem) -> tuple[float, int, int]:
        label = (
            item.evidence_classification.classification
            if item.evidence_classification is not None
            else EvidenceRelevanceLabel.INSUFFICIENT_EVIDENCE
        )
        b_rank = item.baseline_rank or 999
        rank_bonus = 1.0 / (1.0 + (b_rank - 1) * 0.15)
        score = _EVIDENCE_TIER_WEIGHT.get(label, 0.0) + rank_bonus
        return (-score, b_rank, item.passage_id)

    sorted_pool = sorted(candidates, key=_sort_key)

    statutory_context_results = [
        item
        for item in sorted_pool
        if item.evidence_classification is not None
        and item.evidence_classification.classification == EvidenceRelevanceLabel.STATUTORY_CONTEXT
    ]

    viable_docs = {
        item.document_id
        for item in sorted_pool
        if item.evidence_classification is None
        or item.evidence_classification.classification != EvidenceRelevanceLabel.INSUFFICIENT_EVIDENCE
    }
    apply_cap = max_per_doc > 0 and len(viable_docs) >= min(top_k, 3)

    if not apply_cap:
        return (sorted_pool[:top_k], statutory_context_results)

    selected: list[RetrievalResultItem] = []
    selected_ids: set[int] = set()
    doc_counts: dict[object, int] = {}
    deferred: list[RetrievalResultItem] = []

    for tier in _EVIDENCE_TIER_ORDER:
        tier_items = [
            item
            for item in sorted_pool
            if (
                item.evidence_classification.classification
                if item.evidence_classification is not None
                else EvidenceRelevanceLabel.INSUFFICIENT_EVIDENCE
            )
            == tier
        ]
        tier_deferred: list[RetrievalResultItem] = []
        for item in tier_items:
            if item.passage_id in selected_ids:
                continue
            if doc_counts.get(item.document_id, 0) < max_per_doc:
                selected.append(item)
                selected_ids.add(item.passage_id)
                doc_counts[item.document_id] = doc_counts.get(item.document_id, 0) + 1
                if len(selected) >= top_k:
                    return (selected, statutory_context_results)
            else:
                tier_deferred.append(item)
        deferred.extend(tier_deferred)
        if tier in (
            EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            EvidenceRelevanceLabel.INDIRECTLY_RELEVANT,
        ):
            for item in deferred:
                if item.passage_id in selected_ids:
                    continue
                selected.append(item)
                selected_ids.add(item.passage_id)
                if len(selected) >= top_k:
                    return (selected, statutory_context_results)
            deferred.clear()

    for item in [*deferred, *sorted_pool]:
        if item.passage_id in selected_ids:
            continue
        selected.append(item)
        selected_ids.add(item.passage_id)
        if len(selected) >= top_k:
            break

    return (selected[:top_k], statutory_context_results)


def select_diverse_evidence(
    candidates: list[RetrievalResultItem],
    *,
    top_k: int,
    max_per_doc: int = 2,
    diversity_mode: DiversityMode = "adaptive",
    config: AdaptiveDiversityConfig | None = None,
    selection_trace_out: list[dict[str, Any]] | None = None,
    policy_summary_out: dict[str, Any] | None = None,
) -> tuple[list[RetrievalResultItem], list[RetrievalResultItem]]:
    """Rerank classified candidates with adaptive (or fixed-cap) diversity without suppressing strong reasoning.

    Returns ``(selected_results, statutory_context_results)``.
    """
    if not candidates or top_k <= 0:
        return ([], [])

    if diversity_mode == "fixed_cap":
        if policy_summary_out is not None:
            policy_summary_out["diversity_mode"] = "fixed_cap"
            policy_summary_out["soft_doc_cap"] = max_per_doc
        return _select_fixed_cap_evidence(candidates, top_k=top_k, max_per_doc=max_per_doc)

    cfg = config or AdaptiveDiversityConfig(soft_doc_cap=max(1, max_per_doc))
    if max_per_doc != cfg.soft_doc_cap and config is None:
        cfg = AdaptiveDiversityConfig(soft_doc_cap=max(1, max_per_doc))

    strengths = _compute_retrieval_strengths(candidates)

    def _intrinsic_score(item: RetrievalResultItem) -> float:
        stmt = (
            item.evidence_classification.statement_type
            if item.evidence_classification is not None
            else "factual_background"
        )
        return strengths.get(item.passage_id, 0.0) + _STATEMENT_QUALITY_BONUS.get(stmt, 0.0)

    def _tier_of(item: RetrievalResultItem) -> EvidenceRelevanceLabel:
        return (
            item.evidence_classification.classification
            if item.evidence_classification is not None
            else EvidenceRelevanceLabel.INSUFFICIENT_EVIDENCE
        )

    def _is_judgment_context_support(item: RetrievalResultItem) -> bool:
        ev = item.evidence_classification
        if ev is None:
            return False
        return bool(
            getattr(ev, "provides_judgment_context", False)
            and ev.classification
            in (
                EvidenceRelevanceLabel.INDIRECTLY_RELEVANT,
                EvidenceRelevanceLabel.STATUTORY_CONTEXT,
            )
            and getattr(ev, "evidence_function", None) != EvidenceFunction.PARTY_SUBMISSION
            and ev.statement_type not in ("counsel_submission", "consent_order")
        )

    def _selection_tier(item: RetrievalResultItem) -> EvidenceRelevanceLabel:
        if _is_judgment_context_support(item):
            return EvidenceRelevanceLabel.DIRECTLY_RELEVANT
        return _tier_of(item)

    statutory_context_results = sorted(
        [item for item in candidates if _tier_of(item) == EvidenceRelevanceLabel.STATUTORY_CONTEXT],
        key=lambda item: (-_intrinsic_score(item), item.baseline_rank or 999, item.passage_id),
    )

    selected: list[RetrievalResultItem] = []
    selected_ids: set[int] = set()
    selected_by_doc: dict[object, list[RetrievalResultItem]] = {}
    token_cache: dict[int, set[str]] = {}
    relaxed_tiers: list[str] = []

    for tier in _EVIDENCE_TIER_ORDER:
        tier_items = [
            item
            for item in candidates
            if _selection_tier(item) == tier and item.passage_id not in selected_ids
        ]
        if not tier_items:
            continue

        # Check whether the candidate pool actually contains enough sufficiently relevant distinct judgments
        strong_docs_in_tier = {
            item.document_id
            for item in tier_items
            if strengths.get(item.passage_id, 0.0) >= cfg.min_alternative_strength
        }
        pool_lacks_strong_alternatives = len(strong_docs_in_tier) < cfg.min_viable_alternatives
        relax_factor = cfg.weak_pool_relax_factor if pool_lacks_strong_alternatives else 1.0
        if pool_lacks_strong_alternatives:
            relaxed_tiers.append(tier.value)

        remaining = list(tier_items)
        while remaining and len(selected) < top_k:
            best_item: RetrievalResultItem | None = None
            best_key: tuple[float, int, int] | None = None
            best_meta: dict[str, Any] = {}

            for item in remaining:
                intrinsic = _intrinsic_score(item)
                prior_doc_items = selected_by_doc.get(item.document_id, [])
                prior_count = len(prior_doc_items)

                distinct_reasoning = True
                max_jaccard = 0.0
                if prior_count == 0:
                    raw_penalty = 0.0
                elif prior_count < cfg.soft_doc_cap:
                    raw_penalty = cfg.second_passage_nudge * prior_count
                else:
                    distinct_reasoning, max_jaccard = _assess_same_doc_distinctness(
                        item,
                        prior_doc_items,
                        token_cache,
                        max_distinct_jaccard=cfg.max_distinct_jaccard,
                    )
                    if distinct_reasoning:
                        base_pen = cfg.distinct_over_cap_penalty
                    elif max_jaccard >= cfg.max_distinct_jaccard:
                        base_pen = cfg.redundant_over_cap_penalty
                    else:
                        base_pen = cfg.neutral_over_cap_penalty
                    over_steps = prior_count - cfg.soft_doc_cap
                    raw_penalty = base_pen + (over_steps * cfg.repeat_step_penalty)

                penalty = round(raw_penalty * relax_factor, 6)
                is_context_support = _is_judgment_context_support(item)
                # Keep primary DIRECTLY_RELEVANT holdings ahead of same-judgment contextual support
                context_offset = 0.14 if is_context_support else 0.0
                effective_score = round(intrinsic - penalty - context_offset, 6)
                b_rank = item.baseline_rank or 999
                cand_key = (-effective_score, b_rank, item.passage_id)

                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_item = item
                    best_meta = {
                        "passage_id": item.passage_id,
                        "document_id": str(item.document_id),
                        "baseline_rank": b_rank,
                        "tier": _tier_of(item).value,
                        "selection_tier": tier.value,
                        "context_support": is_context_support,
                        "retrieval_strength": strengths.get(item.passage_id, 0.0),
                        "intrinsic_score": round(intrinsic, 4),
                        "doc_occurrence": prior_count + 1,
                        "distinct_reasoning": distinct_reasoning,
                        "max_overlap_jaccard": max_jaccard,
                        "penalty": penalty,
                        "effective_score": effective_score,
                        "pool_relaxed": pool_lacks_strong_alternatives,
                    }

            assert best_item is not None
            selected.append(best_item)
            selected_ids.add(best_item.passage_id)
            selected_by_doc.setdefault(best_item.document_id, []).append(best_item)
            if selection_trace_out is not None:
                selection_trace_out.append(best_meta)
            remaining = [it for it in remaining if it.passage_id != best_item.passage_id]

        if len(selected) >= top_k:
            break

    if policy_summary_out is not None:
        policy_summary_out["diversity_mode"] = "adaptive"
        policy_summary_out["adaptive_policy"] = cfg.to_dict()
        policy_summary_out["relaxed_tiers"] = relaxed_tiers
        policy_summary_out["unique_documents_selected"] = len(selected_by_doc)
        policy_summary_out["max_passages_from_single_doc"] = (
            max((len(v) for v in selected_by_doc.values()), default=0)
        )

    return (selected[:top_k], statutory_context_results)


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
        issue_aware: bool = False,
        max_passages_per_doc: int = 2,
        diversity_mode: DiversityMode = "adaptive",
        diversity_config: AdaptiveDiversityConfig | None = None,
    ) -> RetrievalResponseData:
        """Execute search in 'bm25', 'semantic', or 'hybrid' mode with optional issue-aware reranking."""
        started = time.perf_counter()
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query must not be blank.")

        issue_profile: LegalIssueProfile | None = (
            analyze_legal_issue(cleaned_query) if issue_aware else None
        )
        bm25_query = (
            issue_profile.expanded_query
            if (issue_profile is not None and issue_profile.expanded_query)
            else cleaned_query
        )

        active_filters = filters if (filters is not None and not filters.is_empty()) else None
        allowed_passage_ids: set[int] | None = None
        index_metadata: dict[str, Any] = {}
        if issue_profile is not None:
            index_metadata["issue_aware"] = True
            index_metadata["issue_profile"] = issue_profile.to_dict()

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
                    issue_profile=issue_profile,
                )

        bm25_results: list[tuple[int, float]] = []
        semantic_results: list[tuple[int, float]] = []

        candidate_k = max(top_k * 4, 25) if (mode == "hybrid" or issue_aware) else top_k

        if mode in ("bm25", "hybrid"):
            bm25_results, bm25_manifest = self._bm25.search(
                bm25_query,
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
            pool_ids = [pid for pid, _ in bm25_results[: (candidate_k if issue_aware else top_k)]]
            rrf_map: dict[int, float | None] = {pid: None for pid in pool_ids}
        elif mode == "semantic":
            pool_ids = [pid for pid, _ in semantic_results[: (candidate_k if issue_aware else top_k)]]
            rrf_map = {pid: None for pid in pool_ids}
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
            cutoff = candidate_k if issue_aware else top_k
            pool_ids = [pid for pid, _ in fused[:cutoff]]
            rrf_map = {pid: score for pid, score in fused[:cutoff]}

        baseline_rank_map = {pid: idx + 1 for idx, pid in enumerate(pool_ids)}

        with self._session_factory() as session:
            passages_by_id = PassageRepository(session).get_by_ids_with_provenance(pool_ids)

            pool_items: list[RetrievalResultItem] = []
            for pid in pool_ids:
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

                classified: ClassifiedEvidence | None = None
                if issue_profile is not None:
                    classified = classify_passage_evidence(
                        passage_id=passage.id,
                        document_id=doc.id,
                        physical_page_numbers=physical_pages,
                        passage_text=passage.content,
                        issue_profile=issue_profile,
                    )

                pool_items.append(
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
                        baseline_rank=baseline_rank_map.get(pid),
                        evidence_classification=classified,
                    )
                )

        statutory_context_results: list[RetrievalResultItem] = []
        if issue_aware and issue_profile is not None:
            raw_cls = [
                item.evidence_classification
                for item in pool_items
                if item.evidence_classification is not None
            ]
            calibrated_list = calibrate_judgment_evidence_context(
                raw_cls,
                issue_profile=issue_profile,
            )
            calibrated_by_pid = {c.passage_id: c for c in calibrated_list}
            pool_items = [
                replace(
                    item,
                    evidence_classification=calibrated_by_pid.get(
                        item.passage_id, item.evidence_classification
                    ),
                )
                for item in pool_items
            ]
            selection_trace: list[dict[str, Any]] = []
            policy_summary: dict[str, Any] = {}
            hydrated, statutory_context_results = select_diverse_evidence(
                pool_items,
                top_k=top_k,
                max_per_doc=max_passages_per_doc,
                diversity_mode=diversity_mode,
                config=diversity_config,
                selection_trace_out=selection_trace,
                policy_summary_out=policy_summary,
            )
            index_metadata["statutory_context_count"] = len(statutory_context_results)
            index_metadata.update(policy_summary)
            index_metadata["selection_trace"] = selection_trace
        else:
            hydrated = pool_items[:top_k]

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return RetrievalResponseData(
            query=cleaned_query,
            mode=mode,
            top_k=top_k,
            timing_ms=elapsed_ms,
            index_metadata=index_metadata,
            results=hydrated,
            filters=active_filters,
            issue_profile=issue_profile,
            statutory_context_results=statutory_context_results,
        )
