"""Unit tests for NyayaKhoj evaluation metric calculations."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from cli.run_evaluation import (  # noqa: E402
    dedupe_preserve_order,
    evaluate_retrieval,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_annotation_provenance,
)
from types import SimpleNamespace


def test_dedupe_preserve_order() -> None:
    assert dedupe_preserve_order(["d1", "d2", "d1", "d3", "d2"]) == ["d1", "d2", "d3"]


def test_precision_at_k_and_unanswerable_returns_none() -> None:
    rel_map = {10: 2, 20: 1}
    ranked = [99, 10, 10, 88, 20]
    assert precision_at_k(ranked, rel_map, 5) == pytest.approx(2.0 / 5.0)
    assert precision_at_k(ranked, rel_map, 10) == pytest.approx(2.0 / 10.0)
    assert precision_at_k([10, 20], {}, 5) is None


def test_recall_at_k_and_unanswerable_returns_none() -> None:
    rel_map = {10: 2, 20: 1}
    ranked = [99, 10, 88, 77, 20]
    assert recall_at_k(ranked, rel_map, 1) == pytest.approx(0.0)
    assert recall_at_k(ranked, rel_map, 2) == pytest.approx(0.5)
    assert recall_at_k(ranked, rel_map, 5) == pytest.approx(1.0)
    assert recall_at_k([10, 20], {}, 5) is None


def test_reciprocal_rank() -> None:
    rel_map = {10: 2, 20: 1}
    assert reciprocal_rank([99, 88, 20, 10], rel_map) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank([99, 88], rel_map) == pytest.approx(0.0)
    assert reciprocal_rank([99], {}) is None


def test_ndcg_at_k_graded_relevance() -> None:
    rel_map = {1: 2, 2: 1}
    # Perfect ranking [1, 2] -> nDCG = 1.0
    assert ndcg_at_k([1, 2, 99], rel_map, 10) == pytest.approx(1.0)
    # Inverted ranking [2, 1] -> DCG = 1/1 + 3/log2(3), IDCG = 3/1 + 1/log2(3)
    dcg = 1.0 + 3.0 / math.log2(3)
    idcg = 3.0 + 1.0 / math.log2(3)
    assert ndcg_at_k([2, 1], rel_map, 10) == pytest.approx(dcg / idcg)
    assert ndcg_at_k([1], {}, 10) is None


def test_evaluate_retrieval_groups_by_category_and_provenance() -> None:
    payload = {
        "annotation_policy": {"verification_status": "candidate_unverified"},
        "queries": [
            {
                "query_id": "Q1",
                "category": "Arbitration",
                "question": "Sec 34 test",
                "answerability": "answerable",
                "label_status": "human_verified",
                "expected_documents": [
                    {"document_id": "doc-a", "relevance_grade": 2, "label_status": "human_verified"}
                ],
                "expected_passages": [
                    {"passage_id": 10, "relevance_grade": 2, "label_status": "human_verified"}
                ],
            },
            {
                "query_id": "Q2",
                "category": "Limitation",
                "question": "Limitation test",
                "answerability": "answerable",
                "label_status": "candidate_unverified",
                "expected_documents": [
                    {"document_id": "doc-b", "relevance_grade": 2}
                ],
                "expected_passages": [
                    {"passage_id": 20, "relevance_grade": 2}
                ],
            },
        ],
    }
    prov = summarize_annotation_provenance(payload)
    assert prov["human_verified_queries"] == 1
    assert prov["candidate_or_unverified_queries"] == 1
    assert prov["human_verified_passage_labels"] == 1
    assert prov["candidate_or_unverified_passage_labels"] == 1

    class _FakeRetriever:
        def search(self, *, query: str, mode: str, top_k: int):
            pid, did, fn = (10, "doc-a", "a.pdf") if "Sec 34" in query else (99, "doc-x", "x.pdf")
            return SimpleNamespace(
                timing_ms=12.5,
                results=[SimpleNamespace(passage_id=pid, document_id=did, original_filename=fn)],
            )

    rows, summary = evaluate_retrieval(
        payload,
        _FakeRetriever(),  # type: ignore[arg-type]
        modes=["bm25"],
        top_k=10,
        query_delay_seconds=0.0,
    )
    assert len(rows) == 2
    assert summary["bm25"]["passage_level"]["precision_at_5"] == pytest.approx(0.1)
    assert summary["bm25"]["by_category"]["Arbitration"]["passage_level"]["mrr"] == pytest.approx(1.0)
    assert summary["bm25"]["by_category"]["Limitation"]["passage_level"]["mrr"] == pytest.approx(0.0)
