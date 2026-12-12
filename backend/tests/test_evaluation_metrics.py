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
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_dedupe_preserve_order() -> None:
    assert dedupe_preserve_order(["d1", "d2", "d1", "d3", "d2"]) == ["d1", "d2", "d3"]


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
