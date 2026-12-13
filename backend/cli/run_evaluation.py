"""Reproducible retrieval and QA evaluation script for NyayaKhoj."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import joinedload, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import PROJECT_ROOT, Settings, get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.db.models import (  # noqa: E402
    Document,
    DocumentMetadata,
    DocumentPage,
    Passage,
    PassagePageSpan,
    QACitation,
    QATurn,
)
from app.db.models.enums import CommercialStatus, DocumentType  # noqa: E402
from app.db.session import get_session_factory  # noqa: E402
from app.generation.qa_service import QAService  # noqa: E402
from app.retrieval.bm25_index import BM25IndexManager  # noqa: E402
from app.retrieval.faiss_index import FaissIndexManager  # noqa: E402
from app.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from app.retrieval.schemas import SearchFilters  # noqa: E402

DEFAULT_QUERIES_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_queries.json"
DEFAULT_RETRIEVAL_CSV = PROJECT_ROOT / "data" / "evaluation" / "retrieval_results.csv"
DEFAULT_FILTER_CSV = PROJECT_ROOT / "data" / "evaluation" / "filter_evaluation_results.csv"
DEFAULT_QA_CSV = PROJECT_ROOT / "data" / "evaluation" / "qa_results.csv"
DEFAULT_MANUAL_JUDGMENTS_PATH = PROJECT_ROOT / "data" / "evaluation" / "qa_manual_judgments.json"
DEFAULT_SUMMARY_JSON = PROJECT_ROOT / "data" / "evaluation" / "evaluation_summary.json"

ALL_MODES = (
    "bm25",
    "semantic",
    "hybrid",
    "hybrid_issue_aware",
    "hybrid_issue_fixed_cap",
    "hybrid_issue_adaptive",
)
DEFAULT_MODES = ("bm25", "semantic", "hybrid")


def dedupe_preserve_order(items: Sequence[Any]) -> list[Any]:
    """Deduplicate items while keeping first-seen ranking order."""
    seen: set[Any] = set()
    ordered: list[Any] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def precision_at_k(
    ranked_ids: Sequence[Any],
    relevance_map: Mapping[Any, int],
    k: int,
) -> float | None:
    """Compute Precision@k over top-k unique ranked IDs using fixed denominator k.

    Returns None when no ground-truth relevant items exist (unanswerable queries).
    """
    relevant = {item_id for item_id, grade in relevance_map.items() if grade >= 1}
    if not relevant:
        return None
    if k <= 0:
        return 0.0
    top_k_unique = dedupe_preserve_order(ranked_ids)[:k]
    return len(set(top_k_unique) & relevant) / k


def recall_at_k(
    ranked_ids: Sequence[Any],
    relevance_map: Mapping[Any, int],
    k: int,
) -> float | None:
    """Compute Recall@k for binary relevance (grade >= 1). Returns None if unanswerable."""
    relevant = {item_id for item_id, grade in relevance_map.items() if grade >= 1}
    if not relevant:
        return None
    top_k_unique = set(dedupe_preserve_order(ranked_ids)[:k])
    return len(top_k_unique & relevant) / len(relevant)


def reciprocal_rank(
    ranked_ids: Sequence[Any],
    relevance_map: Mapping[Any, int],
) -> float | None:
    """Compute Reciprocal Rank of the first relevant result (grade >= 1)."""
    relevant = {item_id for item_id, grade in relevance_map.items() if grade >= 1}
    if not relevant:
        return None
    for idx, item_id in enumerate(dedupe_preserve_order(ranked_ids), start=1):
        if item_id in relevant:
            return 1.0 / idx
    return 0.0


def dcg_at_k(relevances: Sequence[int], k: int) -> float:
    """Compute Discounted Cumulative Gain at rank cutoff k using 2^rel - 1 gains."""
    score = 0.0
    for idx, rel in enumerate(relevances[:k]):
        if rel > 0:
            score += (2**rel - 1) / math.log2(idx + 2)
    return score


def ndcg_at_k(
    ranked_ids: Sequence[Any],
    relevance_map: Mapping[Any, int],
    k: int,
) -> float | None:
    """Compute nDCG@k using graded relevance labels. Returns None if IDCG == 0."""
    ideal_grades = sorted((grade for grade in relevance_map.values() if grade > 0), reverse=True)
    idcg = dcg_at_k(ideal_grades, k)
    if idcg == 0.0:
        return None
    unique_ranked = dedupe_preserve_order(ranked_ids)
    actual_grades = [int(relevance_map.get(item_id, 0)) for item_id in unique_ranked]
    return dcg_at_k(actual_grades, k) / idcg


def _fmt_float(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "N/A"


def _mean(values: Sequence[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def build_retriever(settings: Settings) -> HybridRetriever:
    """Instantiate HybridRetriever using configured indexes and PostgreSQL."""
    return HybridRetriever(
        settings=settings,
        session_factory=get_session_factory(),
        bm25_manager=BM25IndexManager(settings.indexes_dir / "bm25"),
        faiss_manager=FaissIndexManager(settings.indexes_dir / "faiss"),
    )


def _empty_metric_bucket() -> dict[str, list[float | None]]:
    return {
        "p_p5": [],
        "p_p10": [],
        "p_r5": [],
        "p_r10": [],
        "p_mrr": [],
        "p_ndcg10": [],
        "d_p5": [],
        "d_p10": [],
        "d_r5": [],
        "d_r10": [],
        "d_mrr": [],
        "d_ndcg10": [],
        "unique_docs_top10": [],
        "unique_rel_docs_top10": [],
        "direct_evidence_count": [],
        "direct_evidence_any": [],
        "latency_ms": [],
    }


def _aggregate_metric_bucket(stats: dict[str, list[float | None]]) -> dict[str, Any]:
    return {
        "evaluated_answerable_queries": len([v for v in stats["p_mrr"] if v is not None]),
        "mean_latency_ms": _mean(stats["latency_ms"]),
        "passage_level": {
            "precision_at_5": _mean(stats["p_p5"]),
            "precision_at_10": _mean(stats["p_p10"]),
            "recall_at_5": _mean(stats["p_r5"]),
            "recall_at_10": _mean(stats["p_r10"]),
            "mrr": _mean(stats["p_mrr"]),
            "ndcg_at_10": _mean(stats["p_ndcg10"]),
        },
        "document_level": {
            "precision_at_5": _mean(stats["d_p5"]),
            "precision_at_10": _mean(stats["d_p10"]),
            "recall_at_5": _mean(stats["d_r5"]),
            "recall_at_10": _mean(stats["d_r10"]),
            "mrr": _mean(stats["d_mrr"]),
            "ndcg_at_10": _mean(stats["d_ndcg10"]),
            "mean_unique_docs_top10": _mean(stats["unique_docs_top10"]),
            "mean_unique_relevant_docs_top10": _mean(stats["unique_rel_docs_top10"]),
        },
        "evidence_classification": {
            "mean_direct_passages_top10": _mean(stats["direct_evidence_count"]),
            "direct_evidence_query_coverage": _mean(stats["direct_evidence_any"]),
        },
    }


def summarize_annotation_provenance(queries_payload: dict[str, Any]) -> dict[str, Any]:
    """Count human-verified vs. unverified candidate relevance annotations."""
    default_status = str(
        (queries_payload.get("annotation_policy") or {}).get("verification_status")
        or "candidate_unverified"
    )
    human_queries = 0
    candidate_queries = 0
    human_doc_labels = 0
    candidate_doc_labels = 0
    human_passage_labels = 0
    candidate_passage_labels = 0

    for query_obj in queries_payload.get("queries", []):
        q_status = str(query_obj.get("label_status") or default_status)
        if q_status == "human_verified":
            human_queries += 1
        else:
            candidate_queries += 1

        for doc_item in query_obj.get("expected_documents", []):
            d_status = str(doc_item.get("label_status") or q_status)
            if d_status == "human_verified":
                human_doc_labels += 1
            else:
                candidate_doc_labels += 1

        for p_item in query_obj.get("expected_passages", []):
            p_status = str(p_item.get("label_status") or q_status)
            if p_status == "human_verified":
                human_passage_labels += 1
            else:
                candidate_passage_labels += 1

    return {
        "default_verification_status": default_status,
        "human_verified_queries": human_queries,
        "candidate_or_unverified_queries": candidate_queries,
        "human_verified_document_labels": human_doc_labels,
        "candidate_or_unverified_document_labels": candidate_doc_labels,
        "human_verified_passage_labels": human_passage_labels,
        "candidate_or_unverified_passage_labels": candidate_passage_labels,
    }


def evaluate_retrieval(
    queries_payload: dict[str, Any],
    retriever: HybridRetriever,
    modes: Sequence[str],
    top_k: int,
    query_delay_seconds: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all configured retrieval modes across curated queries and compute metrics."""
    rows: list[dict[str, Any]] = []
    per_mode_stats: dict[str, dict[str, list[float | None]]] = {
        mode: _empty_metric_bucket() for mode in modes
    }
    per_mode_category_stats: dict[str, dict[str, dict[str, list[float | None]]]] = {
        mode: {} for mode in modes
    }
    mode_errors: dict[str, int] = {mode: 0 for mode in modes}

    queries = queries_payload.get("queries", [])
    default_label_status = str(
        (queries_payload.get("annotation_policy") or {}).get("verification_status")
        or "candidate_unverified"
    )
    for q_idx, query_obj in enumerate(queries):
        query_id = str(query_obj["query_id"])
        question = str(query_obj["question"])
        answerability = str(query_obj["answerability"])
        topic = str(query_obj.get("topic", ""))
        category = str(query_obj.get("category") or topic or "Uncategorized")
        label_status = str(query_obj.get("label_status") or default_label_status)

        passage_rel_map: dict[int, int] = {
            int(p["passage_id"]): int(p["relevance_grade"])
            for p in query_obj.get("expected_passages", [])
        }
        doc_rel_map: dict[str, int] = {
            str(d["document_id"]): int(d["relevance_grade"])
            for d in query_obj.get("expected_documents", [])
        }

        for mode in modes:
            if (
                mode
                in (
                    "semantic",
                    "hybrid",
                    "hybrid_issue_aware",
                    "hybrid_issue_fixed_cap",
                    "hybrid_issue_adaptive",
                )
                and q_idx > 0
                and query_delay_seconds > 0
            ):
                time.sleep(query_delay_seconds)

            try:
                if mode == "hybrid_issue_fixed_cap":
                    response = retriever.search(
                        query=question,
                        mode="hybrid",
                        top_k=top_k,
                        issue_aware=True,
                        diversity_mode="fixed_cap",
                    )
                elif mode in ("hybrid_issue_aware", "hybrid_issue_adaptive"):
                    response = retriever.search(
                        query=question,
                        mode="hybrid",
                        top_k=top_k,
                        issue_aware=True,
                        diversity_mode="adaptive",
                    )
                else:
                    response = retriever.search(query=question, mode=mode, top_k=top_k)  # type: ignore[arg-type]
                ranked_passage_ids = [int(r.passage_id) for r in response.results]
                ranked_doc_ids = dedupe_preserve_order([str(r.document_id) for r in response.results])
                top_doc_filenames = dedupe_preserve_order(
                    [r.original_filename for r in response.results]
                )[:5]

                p_p5 = precision_at_k(ranked_passage_ids, passage_rel_map, 5)
                p_p10 = precision_at_k(ranked_passage_ids, passage_rel_map, 10)
                p_r5 = recall_at_k(ranked_passage_ids, passage_rel_map, 5)
                p_r10 = recall_at_k(ranked_passage_ids, passage_rel_map, 10)
                p_mrr = reciprocal_rank(ranked_passage_ids, passage_rel_map)
                p_ndcg10 = ndcg_at_k(ranked_passage_ids, passage_rel_map, 10)

                d_p5 = precision_at_k(ranked_doc_ids, doc_rel_map, 5)
                d_p10 = precision_at_k(ranked_doc_ids, doc_rel_map, 10)
                d_r5 = recall_at_k(ranked_doc_ids, doc_rel_map, 5)
                d_r10 = recall_at_k(ranked_doc_ids, doc_rel_map, 10)
                d_mrr = reciprocal_rank(ranked_doc_ids, doc_rel_map)
                d_ndcg10 = ndcg_at_k(ranked_doc_ids, doc_rel_map, 10)

                matched_passages = [
                    pid for pid in ranked_passage_ids if passage_rel_map.get(pid, 0) >= 1
                ]
                matched_docs = [did for did in ranked_doc_ids if doc_rel_map.get(did, 0) >= 1]
                unique_docs_10 = float(len(ranked_doc_ids[:10]))
                unique_rel_docs_10 = (
                    float(len(matched_docs))
                    if any(g >= 1 for g in doc_rel_map.values())
                    else None
                )
                has_cls = any(
                    getattr(r, "evidence_classification", None) is not None
                    for r in response.results
                )
                direct_hits = (
                    sum(
                        1
                        for r in response.results
                        if getattr(r, "evidence_classification", None) is not None
                        and r.evidence_classification.classification.value == "DIRECTLY_RELEVANT"
                    )
                    if has_cls
                    else None
                )
                direct_any = (1.0 if (direct_hits or 0) > 0 else 0.0) if direct_hits is not None else None

                if answerability in ("answerable", "partially_answerable"):
                    cat_bucket = per_mode_category_stats[mode].setdefault(
                        category, _empty_metric_bucket()
                    )
                    for target_bucket in (per_mode_stats[mode], cat_bucket):
                        target_bucket["p_p5"].append(p_p5)
                        target_bucket["p_p10"].append(p_p10)
                        target_bucket["p_r5"].append(p_r5)
                        target_bucket["p_r10"].append(p_r10)
                        target_bucket["p_mrr"].append(p_mrr)
                        target_bucket["p_ndcg10"].append(p_ndcg10)
                        target_bucket["d_p5"].append(d_p5)
                        target_bucket["d_p10"].append(d_p10)
                        target_bucket["d_r5"].append(d_r5)
                        target_bucket["d_r10"].append(d_r10)
                        target_bucket["d_mrr"].append(d_mrr)
                        target_bucket["d_ndcg10"].append(d_ndcg10)
                        target_bucket["unique_docs_top10"].append(unique_docs_10)
                        target_bucket["unique_rel_docs_top10"].append(unique_rel_docs_10)
                        target_bucket["direct_evidence_count"].append(
                            float(direct_hits) if direct_hits is not None else None
                        )
                        target_bucket["direct_evidence_any"].append(direct_any)
                        target_bucket["latency_ms"].append(float(response.timing_ms))
                per_mode_stats[mode]["latency_ms"].append(float(response.timing_ms))

                rows.append(
                    {
                        "query_id": query_id,
                        "category": category,
                        "answerability": answerability,
                        "label_status": label_status,
                        "topic": topic,
                        "mode": mode,
                        "status": "ok",
                        "timing_ms": f"{response.timing_ms:.2f}",
                        "passage_precision_at_5": _fmt_float(p_p5),
                        "passage_precision_at_10": _fmt_float(p_p10),
                        "passage_recall_at_5": _fmt_float(p_r5),
                        "passage_recall_at_10": _fmt_float(p_r10),
                        "passage_mrr": _fmt_float(p_mrr),
                        "passage_ndcg_at_10": _fmt_float(p_ndcg10),
                        "doc_precision_at_5": _fmt_float(d_p5),
                        "doc_precision_at_10": _fmt_float(d_p10),
                        "doc_recall_at_5": _fmt_float(d_r5),
                        "doc_recall_at_10": _fmt_float(d_r10),
                        "doc_mrr": _fmt_float(d_mrr),
                        "doc_ndcg_at_10": _fmt_float(d_ndcg10),
                        "unique_docs_top10": int(unique_docs_10),
                        "unique_relevant_docs_top10": int(unique_rel_docs_10) if unique_rel_docs_10 is not None else "N/A",
                        "direct_evidence_count": direct_hits if direct_hits is not None else "N/A",
                        "retrieved_passage_ids": "|".join(str(pid) for pid in ranked_passage_ids),
                        "retrieved_doc_filenames": "|".join(top_doc_filenames),
                        "matched_expected_passages": "|".join(str(pid) for pid in matched_passages),
                        "matched_expected_docs": "|".join(matched_docs),
                        "error_detail": "",
                    }
                )
            except Exception as exc:
                mode_errors[mode] += 1
                rows.append(
                    {
                        "query_id": query_id,
                        "category": category,
                        "answerability": answerability,
                        "label_status": label_status,
                        "topic": topic,
                        "mode": mode,
                        "status": "error",
                        "timing_ms": "",
                        "passage_precision_at_5": "N/A",
                        "passage_precision_at_10": "N/A",
                        "passage_recall_at_5": "N/A",
                        "passage_recall_at_10": "N/A",
                        "passage_mrr": "N/A",
                        "passage_ndcg_at_10": "N/A",
                        "doc_precision_at_5": "N/A",
                        "doc_precision_at_10": "N/A",
                        "doc_recall_at_5": "N/A",
                        "doc_recall_at_10": "N/A",
                        "doc_mrr": "N/A",
                        "doc_ndcg_at_10": "N/A",
                        "unique_docs_top10": "N/A",
                        "unique_relevant_docs_top10": "N/A",
                        "direct_evidence_count": "N/A",
                        "retrieved_passage_ids": "",
                        "retrieved_doc_filenames": "",
                        "matched_expected_passages": "",
                        "matched_expected_docs": "",
                        "error_detail": f"{type(exc).__name__}: {exc}",
                    }
                )

    summary_by_mode: dict[str, Any] = {}
    for mode in modes:
        agg = _aggregate_metric_bucket(per_mode_stats[mode])
        agg["errors"] = mode_errors[mode]
        agg["by_category"] = {
            cat: _aggregate_metric_bucket(cat_stats)
            for cat, cat_stats in per_mode_category_stats[mode].items()
        }
        summary_by_mode[mode] = agg
    return rows, summary_by_mode


def evaluate_search_filters(
    retriever: HybridRetriever,
    session_factory: sessionmaker[Session],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify PostgreSQL pre-ranking filter correctness across supported and missing facets."""
    cases: list[dict[str, Any]] = [
        {
            "case_id": "F01",
            "dimension": "court",
            "query": "arbitral award patent illegality",
            "filters": SearchFilters(courts=["Supreme Court of India"]),
            "sql_where": lambda: [Document.court_name == "Supreme Court of India"],
        },
        {
            "case_id": "F02",
            "dimension": "court",
            "query": "bank guarantee arbitration",
            "filters": SearchFilters(courts=["High Court of Delhi"]),
            "sql_where": lambda: [Document.court_name == "High Court of Delhi"],
        },
        {
            "case_id": "F03",
            "dimension": "court",
            "query": "arbitration appointment",
            "filters": SearchFilters(courts=["Madras High Court"]),
            "sql_where": lambda: [Document.court_name == "Madras High Court"],
        },
        {
            "case_id": "F04",
            "dimension": "document_type",
            "query": "Section 34 arbitral award",
            "filters": SearchFilters(document_types=[DocumentType.FINAL_JUDGMENT]),
            "sql_where": lambda: [Document.document_type == DocumentType.FINAL_JUDGMENT],
        },
        {
            "case_id": "F05",
            "dimension": "document_type",
            "query": "petition disposed withdrawn",
            "filters": SearchFilters(document_types=[DocumentType.PROCEDURAL_ORDER]),
            "sql_where": lambda: [Document.document_type == DocumentType.PROCEDURAL_ORDER],
        },
        {
            "case_id": "F06",
            "dimension": "document_type",
            "query": "arbitration contract dispute",
            "filters": SearchFilters(document_types=[DocumentType.UNKNOWN]),
            "sql_where": lambda: [Document.document_type == DocumentType.UNKNOWN],
        },
        {
            "case_id": "F07",
            "dimension": "commercial_status",
            "query": "arbitration petition",
            "filters": SearchFilters(commercial_statuses=[CommercialStatus.CANDIDATE]),
            "sql_where": lambda: [Document.commercial_status == CommercialStatus.CANDIDATE],
        },
        {
            "case_id": "F08",
            "dimension": "commercial_status",
            "query": "Section 34 public policy",
            "filters": SearchFilters(commercial_statuses=[CommercialStatus.UNVERIFIED]),
            "sql_where": lambda: [Document.commercial_status == CommercialStatus.UNVERIFIED],
        },
        {
            "case_id": "F09",
            "dimension": "bench_null_exclusion",
            "query": "arbitration",
            "filters": SearchFilters(benches=["Madras"]),
            "sql_where": lambda: [
                func.coalesce(Document.bench_label, Document.aws_bench) == "Madras"
            ],
        },
        {
            "case_id": "F10",
            "dimension": "years",
            "query": "arbitration section 11",
            "filters": SearchFilters(years=[2024, 2025]),
            "sql_where": lambda: [Document.year.in_([2024, 2025])],
        },
        {
            "case_id": "F11",
            "dimension": "filename_wildcard_escape",
            "query": "bank guarantee",
            "filters": SearchFilters(filename_contains="2019_15_"),
            "sql_where": lambda: [
                Document.original_filename.ilike("%2019\\_15\\_%", escape="\\")
            ],
        },
        {
            "case_id": "F12",
            "dimension": "compound_and",
            "query": "arbitration award",
            "filters": SearchFilters(
                courts=["High Court of Delhi"],
                document_types=[DocumentType.FINAL_JUDGMENT],
                commercial_statuses=[CommercialStatus.CANDIDATE],
            ),
            "sql_where": lambda: [
                Document.court_name == "High Court of Delhi",
                Document.document_type == DocumentType.FINAL_JUDGMENT,
                Document.commercial_status == CommercialStatus.CANDIDATE,
            ],
        },
        {
            "case_id": "F13",
            "dimension": "disjoint_empty",
            "query": "arbitration",
            "filters": SearchFilters(
                courts=["Supreme Court of India"],
                commercial_statuses=[CommercialStatus.CANDIDATE],
            ),
            "sql_where": lambda: [
                Document.court_name == "Supreme Court of India",
                Document.commercial_status == CommercialStatus.CANDIDATE,
            ],
        },
    ]

    rows: list[dict[str, Any]] = []
    passed_cases = 0

    with session_factory() as db:
        dispute_cat_populated = int(
            db.scalar(
                select(func.count(DocumentMetadata.id)).where(
                    DocumentMetadata.is_current == True,  # noqa: E712
                    DocumentMetadata.dispute_category.is_not(None),
                )
            )
            or 0
        )
        total_docs = int(db.scalar(select(func.count(Document.id))) or 0)

        for case in cases:
            expected_ids = {
                int(pid)
                for pid in db.scalars(
                    select(Passage.id)
                    .join(Document, Passage.document_id == Document.id)
                    .where(*case["sql_where"]())
                ).all()
            }
            resp = retriever.search(
                query=case["query"],
                mode="bm25",
                top_k=10,
                filters=case["filters"],
            )
            actual_eligible = resp.index_metadata.get("eligible_passage_count")
            returned_ids = [int(r.passage_id) for r in resp.results]
            ineligible_leaks = [pid for pid in returned_ids if pid not in expected_ids]
            count_match = actual_eligible == len(expected_ids)
            zero_leaks = len(ineligible_leaks) == 0
            # Empty case must return 0 results; non-empty should return >0 for matching terms
            non_empty_ok = (len(returned_ids) == 0) if len(expected_ids) == 0 else True
            ok = count_match and zero_leaks and non_empty_ok
            if ok:
                passed_cases += 1

            rows.append(
                {
                    "case_id": case["case_id"],
                    "dimension": case["dimension"],
                    "filter_payload": json.dumps(case["filters"].to_metadata_dict()),
                    "expected_eligible_passages": len(expected_ids),
                    "actual_eligible_passages": actual_eligible,
                    "returned_count": len(returned_ids),
                    "ineligible_leaks": len(ineligible_leaks),
                    "passed": ok,
                }
            )

    summary = {
        "total_filter_cases": len(cases),
        "passed_filter_cases": passed_cases,
        "failed_filter_cases": len(cases) - passed_cases,
        "dispute_category_filter_audit": {
            "supported_in_search_filters": False,
            "populated_documents": dispute_cat_populated,
            "total_documents": total_docs,
            "note": (
                "SearchFilters (app/retrieval/schemas.py) and resolve_filtered_passage_ids() "
                "(app/db/repositories/passage_repository.py) currently filter by courts, years, "
                "benches, document_types, commercial_statuses, and filename_contains, but do not "
                "yet support document_metadata.dispute_category."
            ),
        },
    }
    return rows, summary


def _default_qa_cases(queries_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Select curated QA cases pairing logged PostgreSQL runs and representative queries."""
    by_id = {q["query_id"]: q for q in queries_payload.get("queries", [])}
    return [
        {
            "eval_case_id": "QA01",
            "query_id": "Q01",
            "answerability": "answerable",
            "question": "What grounds are discussed for challenging an arbitral award under Section 34?",
            "requested_mode": "hybrid",
            "top_k": 3,
            "expected_abstain": False,
            "pinned_turn_id": "2ae47c11-4f11-4490-902b-89a7c2440181",
        },
        {
            "eval_case_id": "QA02",
            "query_id": "Q01",
            "answerability": "answerable",
            "question": "What grounds are discussed for challenging an arbitral award under Section 34?",
            "requested_mode": "hybrid",
            "top_k": 5,
            "expected_abstain": False,
            "pinned_turn_id": "b061c280-4e17-436d-9dbf-507db8b58656",
        },
        {
            "eval_case_id": "QA03",
            "query_id": "Q01",
            "answerability": "answerable",
            "question": "What grounds under Section 34 are listed by the petitioner regarding bias, delay, and illegal deductions?",
            "requested_mode": "bm25",
            "top_k": 5,
            "expected_abstain": False,
            "pinned_turn_id": "241d83cc-fad7-43ff-a77c-35ebd48a9e44",
        },
        {
            "eval_case_id": "QA04",
            "query_id": "Q04",
            "answerability": "answerable",
            "question": by_id["Q04"]["question"],
            "requested_mode": "hybrid",
            "top_k": 3,
            "expected_abstain": False,
            "pinned_turn_id": "6b233bb0-aa48-4854-9059-5239e42d5613",
        },
        {
            "eval_case_id": "QA05",
            "query_id": "Q05",
            "answerability": "answerable",
            "question": by_id["Q05"]["question"],
            "requested_mode": "hybrid",
            "top_k": 3,
            "expected_abstain": False,
            "pinned_turn_id": "27b315a2-ed15-45a6-9aba-621984357c7b",
        },
        {
            "eval_case_id": "QA06",
            "query_id": "Q08",
            "answerability": "unanswerable",
            "question": by_id["Q08"]["question"],
            "requested_mode": "hybrid",
            "top_k": 3,
            "expected_abstain": True,
            "pinned_turn_id": "c7145311-9ab4-421e-8c6a-bc4489f38b63",
        },
        {
            "eval_case_id": "QA07",
            "query_id": "Q08",
            "answerability": "unanswerable",
            "question": by_id["Q08"]["question"],
            "requested_mode": "bm25",
            "top_k": 5,
            "expected_abstain": True,
            "pinned_turn_id": "ece3bc5d-66ad-4031-859f-538395167ca9",
        },
        {
            "eval_case_id": "QA08",
            "query_id": "Q09",
            "answerability": "unanswerable",
            "question": by_id["Q09"]["question"],
            "requested_mode": "hybrid",
            "top_k": 3,
            "expected_abstain": True,
            "pinned_turn_id": "73403c9c-8390-41a9-a4f5-42bb8c4801a2",
        },
    ]


def evaluate_qa_cases(
    queries_payload: dict[str, Any],
    settings: Settings,
    retriever: HybridRetriever,
    manual_judgments: dict[str, dict[str, Any]],
    run_missing_qa: bool,
    qa_delay_seconds: float,
) -> list[dict[str, Any]]:
    """Inspect logged QA turns (and optionally execute missing ones) with DB citation audits."""
    session_factory = get_session_factory()
    qa_service = QAService(settings=settings, session_factory=session_factory, retriever=retriever)
    cases = _default_qa_cases(queries_payload)
    rows: list[dict[str, Any]] = []
    live_calls_made = 0

    with session_factory() as db:
        for case in cases:
            turn: QATurn | None = None
            if case["pinned_turn_id"]:
                turn = db.scalar(
                    select(QATurn)
                    .options(joinedload(QATurn.citations))
                    .where(QATurn.id == uuid.UUID(case["pinned_turn_id"]))
                )
            else:
                turn = db.scalar(
                    select(QATurn)
                    .options(joinedload(QATurn.citations))
                    .where(
                        QATurn.question == case["question"],
                        QATurn.requested_retrieval_mode == case["requested_mode"],
                        QATurn.generation_status.in_(["success", "abstained", "validation_abstained"]),
                    )
                    .order_by(QATurn.created_at.desc())
                )

            if turn is None and run_missing_qa:
                if live_calls_made > 0 and qa_delay_seconds > 0:
                    time.sleep(qa_delay_seconds)
                try:
                    qa_resp = qa_service.answer_question(
                        question=case["question"],
                        retrieval_mode=case["requested_mode"],
                        top_k=case["top_k"],
                        allow_bm25_fallback=False,
                    )
                    live_calls_made += 1
                    print(
                        json.dumps(
                            {
                                "live_qa_case": case["eval_case_id"],
                                "turn_id": str(qa_resp.turn_id),
                                "abstained": qa_resp.abstained,
                                "answer": qa_resp.answer,
                                "citations": [
                                    {
                                        "citation_id": c.citation_id,
                                        "passage_id": c.passage_id,
                                        "pages": c.physical_page_numbers,
                                        "excerpt": c.supporting_excerpt,
                                    }
                                    for c in qa_resp.citations
                                ],
                                "limitations": qa_resp.limitations,
                            },
                            indent=2,
                        )
                    )
                    turn = db.scalar(
                        select(QATurn)
                        .options(joinedload(QATurn.citations))
                        .where(QATurn.id == uuid.UUID(str(qa_resp.turn_id)))
                    )
                except Exception as exc:
                    rows.append(
                        {
                            "eval_case_id": case["eval_case_id"],
                            "query_id": case["query_id"],
                            "qa_turn_id": "",
                            "answerability": case["answerability"],
                            "question": case["question"],
                            "requested_mode": case["requested_mode"],
                            "actual_mode": "",
                            "top_k": case["top_k"],
                            "generation_status": f"error:{type(exc).__name__}",
                            "abstained": "",
                            "expected_abstain": str(case["expected_abstain"]),
                            "abstention_correct": "",
                            "confidence": "",
                            "latency_ms": "",
                            "retrieved_passage_ids": "",
                            "verified_citation_count": 0,
                            "cited_passage_ids": "",
                            "cited_documents": "",
                            "cited_physical_pages": "",
                            "exact_substring_valid_all": "N/A",
                            "page_provenance_accurate_all": "N/A",
                            "citation_supports_claim": "N/A",
                            "answer_supported_by_evidence": "N/A",
                            "manual_review_notes": str(exc),
                        }
                    )
                    continue

            if turn is None:
                rows.append(
                    {
                        "eval_case_id": case["eval_case_id"],
                        "query_id": case["query_id"],
                        "qa_turn_id": "",
                        "answerability": case["answerability"],
                        "question": case["question"],
                        "requested_mode": case["requested_mode"],
                        "actual_mode": "",
                        "top_k": case["top_k"],
                        "generation_status": "not_executed",
                        "abstained": "",
                        "expected_abstain": str(case["expected_abstain"]),
                        "abstention_correct": "",
                        "confidence": "",
                        "latency_ms": "",
                        "retrieved_passage_ids": "",
                        "verified_citation_count": 0,
                        "cited_passage_ids": "",
                        "cited_documents": "",
                        "cited_physical_pages": "",
                        "exact_substring_valid_all": "N/A",
                        "page_provenance_accurate_all": "N/A",
                        "citation_supports_claim": "not_executed",
                        "answer_supported_by_evidence": "not_executed",
                        "manual_review_notes": "Pass --run-missing-qa to execute this live QA turn.",
                    }
                )
                continue

            # Programmatically verify every logged citation against PostgreSQL source rows.
            cites: list[QACitation] = sorted(
                turn.citations, key=lambda c: (c.citation_id, c.passage_id)
            )
            exact_ok_list: list[bool] = []
            page_ok_list: list[bool] = []
            cited_docs: list[str] = []
            cited_pages_desc: list[str] = []

            for cite in cites:
                passage = db.get(Passage, cite.passage_id)
                doc = db.get(Document, cite.document_id)
                cited_docs.append(doc.original_filename if doc else str(cite.document_id))

                db_pages = sorted(
                    db.scalars(
                        select(DocumentPage.page_number)
                        .join(PassagePageSpan, PassagePageSpan.document_page_id == DocumentPage.id)
                        .where(PassagePageSpan.passage_id == cite.passage_id)
                    ).all()
                )
                cited_pages = sorted(cite.physical_page_numbers or [])
                cited_pages_desc.append(f"P{cite.passage_id}:{cited_pages}")

                exact_ok = bool(passage is not None and cite.supporting_excerpt in passage.content)
                page_ok = bool(cited_pages) and set(cited_pages).issubset(set(db_pages))
                exact_ok_list.append(exact_ok)
                page_ok_list.append(page_ok)

            abstention_correct = (
                "N/A"
                if turn.generation_status == "llm_error"
                else str(bool(turn.abstained) == bool(case["expected_abstain"]))
            )
            manual = manual_judgments.get(case["eval_case_id"], {})
            notes = str(manual.get("notes", "")).strip()
            if not notes and turn.error_detail:
                notes = turn.error_detail

            rows.append(
                {
                    "eval_case_id": case["eval_case_id"],
                    "query_id": case["query_id"],
                    "qa_turn_id": str(turn.id),
                    "answerability": case["answerability"],
                    "question": turn.question,
                    "requested_mode": turn.requested_retrieval_mode,
                    "actual_mode": turn.actual_retrieval_mode or "",
                    "top_k": len(turn.retrieved_passage_ids or []),
                    "generation_status": turn.generation_status,
                    "abstained": str(turn.abstained),
                    "expected_abstain": str(case["expected_abstain"]),
                    "abstention_correct": str(abstention_correct),
                    "confidence": turn.confidence or "",
                    "latency_ms": f"{turn.latency_ms:.2f}" if turn.latency_ms is not None else "",
                    "retrieved_passage_ids": "|".join(str(p) for p in (turn.retrieved_passage_ids or [])),
                    "verified_citation_count": len(cites),
                    "cited_passage_ids": "|".join(str(c.passage_id) for c in cites),
                    "cited_documents": "|".join(dedupe_preserve_order(cited_docs)),
                    "cited_physical_pages": "|".join(cited_pages_desc),
                    "exact_substring_valid_all": str(all(exact_ok_list)) if cites else "N/A",
                    "page_provenance_accurate_all": str(all(page_ok_list)) if cites else "N/A",
                    "citation_supports_claim": str(manual.get("citation_supports_claim", "pending_manual_review")),
                    "answer_supported_by_evidence": str(manual.get("answer_supported_by_evidence", "pending_manual_review")),
                    "manual_review_notes": notes,
                }
            )

    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows to CSV cleanly with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible NyayaKhoj retrieval and QA evaluation."
    )
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--retrieval-out", type=Path, default=DEFAULT_RETRIEVAL_CSV)
    parser.add_argument("--filter-out", type=Path, default=DEFAULT_FILTER_CSV)
    parser.add_argument("--qa-out", type=Path, default=DEFAULT_QA_CSV)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--manual-judgments", type=Path, default=DEFAULT_MANUAL_JUDGMENTS_PATH)
    parser.add_argument("--modes", nargs="+", choices=ALL_MODES, default=list(DEFAULT_MODES))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--query-delay",
        type=float,
        default=1.0,
        help="Seconds to pause between Gemini query-embedding requests (default: 1.0).",
    )
    parser.add_argument(
        "--skip-retrieval",
        action="store_true",
        help="Skip retrieval execution and refresh only QA/filter outputs.",
    )
    parser.add_argument(
        "--skip-qa",
        action="store_true",
        help="Skip QA audit CSV generation (recommended when running retrieval-only expanded benchmarks).",
    )
    parser.add_argument(
        "--eval-filters",
        action="store_true",
        help="Execute search filter verification against live PostgreSQL metadata.",
    )
    parser.add_argument(
        "--run-missing-qa",
        action="store_true",
        help="Execute live Groq QA calls for evaluation cases not yet logged in PostgreSQL.",
    )
    parser.add_argument(
        "--qa-delay",
        type=float,
        default=65.0,
        help="Seconds to pause between live Groq QA calls when --run-missing-qa is set (default: 65.0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)

    if not settings.get_database_url():
        print("ERROR: DATABASE_URL is not configured.", file=sys.stderr)
        return 1

    queries_payload = json.loads(args.queries.read_text(encoding="utf-8"))
    manual_judgments: dict[str, dict[str, Any]] = {}
    if args.manual_judgments.exists():
        manual_judgments = json.loads(args.manual_judgments.read_text(encoding="utf-8"))

    retriever = build_retriever(settings)
    retrieval_summary: dict[str, Any] = {}
    if not args.skip_retrieval:
        retrieval_rows, retrieval_summary = evaluate_retrieval(
            queries_payload=queries_payload,
            retriever=retriever,
            modes=args.modes,
            top_k=args.top_k,
            query_delay_seconds=args.query_delay,
        )
        write_csv(args.retrieval_out, retrieval_rows)
    elif args.summary_out.exists():
        existing_summary = json.loads(args.summary_out.read_text(encoding="utf-8"))
        retrieval_summary = existing_summary.get("retrieval_metrics", {})

    filter_summary: dict[str, Any] | None = None
    if args.eval_filters:
        filter_rows, filter_summary = evaluate_search_filters(
            retriever=retriever,
            session_factory=get_session_factory(),
        )
        write_csv(args.filter_out, filter_rows)

    qa_rows: list[dict[str, Any]] = []
    if not args.skip_qa:
        qa_rows = evaluate_qa_cases(
            queries_payload=queries_payload,
            settings=settings,
            retriever=retriever,
            manual_judgments=manual_judgments,
            run_missing_qa=args.run_missing_qa,
            qa_delay_seconds=args.qa_delay,
        )
        write_csv(args.qa_out, qa_rows)

    summary_payload: dict[str, Any] = {
        "dataset": queries_payload.get("dataset_name"),
        "corpus_scope": queries_payload.get("corpus_scope"),
        "annotation_provenance": summarize_annotation_provenance(queries_payload),
        "total_queries": len(queries_payload.get("queries", [])),
        "answerability_breakdown": {
            label: sum(
                1 for q in queries_payload.get("queries", []) if q.get("answerability") == label
            )
            for label in ("answerable", "partially_answerable", "unanswerable")
        },
        "retrieval_top_k": args.top_k,
        "retrieval_metrics": retrieval_summary,
        "qa_cases_recorded": len(qa_rows),
    }
    if filter_summary is not None:
        summary_payload["filter_evaluation"] = filter_summary

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(json.dumps(summary_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
