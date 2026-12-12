"""Essential Phase 3 unit tests for tokenization, vector validation, RRF, and Search API."""

import uuid
from pathlib import Path

import faiss
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_hybrid_retriever
from app.main import create_app
from app.retrieval.bm25_index import tokenize_legal_text
from app.retrieval.embeddings.base import (
    EmbeddingConfigError,
    EmbeddingProviderError,
    validate_and_normalize_vector,
)
from app.retrieval.exceptions import IndexMissingError, IndexStaleError
from app.retrieval.hybrid_retriever import reciprocal_rank_fusion
from app.retrieval.schemas import RetrievalResponseData, RetrievalResultItem


def test_legal_tokenization_preserves_case_numbers_and_sections() -> None:
    tokens = tokenize_legal_text("O.M.P. (COMM)/217/2022 under Section 11(6) DLHC010171312022")
    assert "o.m.p" in tokens
    assert "comm" in tokens
    assert "217/2022" in tokens
    assert "217" in tokens
    assert "2022" in tokens
    assert "section" in tokens
    assert "11" in tokens
    assert "6" in tokens
    assert "dlhc010171312022" in tokens


def test_validate_and_normalize_vector_checks_bounds_and_normalizes() -> None:
    vec = validate_and_normalize_vector([3.0, 4.0, 0.0], expected_dim=3)
    assert vec.dtype == np.dtype("<f4")
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-6)

    with pytest.raises(EmbeddingProviderError, match="dimension mismatch"):
        validate_and_normalize_vector([1.0, 2.0], expected_dim=3)

    with pytest.raises(EmbeddingProviderError, match="NaN"):
        validate_and_normalize_vector([1.0, float("nan"), 0.0], expected_dim=3)

    with pytest.raises(EmbeddingProviderError, match="zero norm"):
        validate_and_normalize_vector([0.0, 0.0, 0.0], expected_dim=3)


def test_reciprocal_rank_fusion_computes_exact_rrf_scores() -> None:
    # Passage 10 is rank 1 in BM25 and rank 2 in semantic -> 1/61 + 1/62
    # Passage 20 is rank 2 in BM25 and rank 1 in semantic -> 1/62 + 1/61
    # Passage 30 is rank 3 in BM25 only -> 1/63
    fused = reciprocal_rank_fusion([[10, 20, 30], [20, 10]], k=60)
    score_map = dict(fused)
    assert np.isclose(score_map[10], (1.0 / 61.0) + (1.0 / 62.0))
    assert np.isclose(score_map[20], (1.0 / 62.0) + (1.0 / 61.0))
    assert np.isclose(score_map[30], 1.0 / 63.0)
    assert fused[0][0] == 10  # tie broken deterministically by passage_id


def test_faiss_index_idmap2_preserves_non_contiguous_passage_ids(tmp_path: Path) -> None:
    dim = 4
    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    faiss.normalize_L2(vecs)
    ids = np.array([101, 205, 999], dtype=np.int64)

    index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    index.add_with_ids(vecs, ids)

    index_file = tmp_path / "space dir" / "index.faiss"
    index_file.parent.mkdir(parents=True)
    faiss.write_index(index, str(index_file))
    loaded = faiss.read_index(str(index_file))

    q = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    sims, found_ids = loaded.search(q, 2)
    assert int(found_ids[0][0]) == 205
    assert np.isclose(float(sims[0][0]), 1.0, atol=1e-5)


def test_search_endpoint_returns_structured_payload_and_clean_errors() -> None:
    app = create_app()
    client = TestClient(app)

    # Validation check: blank query rejected
    bad_resp = client.post("/api/v1/search", json={"query": "   ", "mode": "bm25", "top_k": 5})
    assert bad_resp.status_code == 422

    # Missing index -> 503
    class MissingStub:
        def search(self, **kwargs):
            raise IndexMissingError("BM25 index missing.")

    app.dependency_overrides[get_hybrid_retriever] = lambda: MissingStub()
    resp_503 = client.post("/api/v1/search", json={"query": "arbitration", "mode": "bm25", "top_k": 5})
    assert resp_503.status_code == 503

    # Stale index -> 409
    class StaleStub:
        def search(self, **kwargs):
            raise IndexStaleError("FAISS index stale.")

    app.dependency_overrides[get_hybrid_retriever] = lambda: StaleStub()
    resp_409 = client.post("/api/v1/search", json={"query": "arbitration", "mode": "hybrid", "top_k": 5})
    assert resp_409.status_code == 409

    # Missing Gemini API key -> 503 without exposing key
    class ConfigErrStub:
        def search(self, **kwargs):
            raise EmbeddingConfigError("Missing GEMINI_API_KEY.")

    app.dependency_overrides[get_hybrid_retriever] = lambda: ConfigErrStub()
    resp_cfg = client.post("/api/v1/search", json={"query": "arbitration", "mode": "semantic", "top_k": 5})
    assert resp_cfg.status_code == 503

    # Happy path stub
    doc_id = uuid.uuid4()

    class HappyStub:
        def search(self, **kwargs):
            return RetrievalResponseData(
                query=kwargs["query"],
                mode=kwargs["mode"],
                top_k=kwargs["top_k"],
                timing_ms=12.3,
                index_metadata={"rrf_k": 60},
                results=[
                    RetrievalResultItem(
                        passage_id=42,
                        passage_text="Section 11 arbitration clause dispute.",
                        document_id=doc_id,
                        original_filename="DLHC010171312022_1_2024-05-22.pdf",
                        local_filename="2024_dhcdb_DLHC010171312022_1_2024-05-22.pdf",
                        court="High Court of Delhi",
                        year=2024,
                        bench="Delhi",
                        document_type="unknown",
                        commercial_status="candidate",
                        physical_page_numbers=[2, 3],
                        bm25_rank=1,
                        bm25_score=9.5,
                        semantic_rank=2,
                        semantic_similarity=0.81,
                        rrf_score=(1.0 / 61.0) + (1.0 / 62.0),
                    )
                ],
            )

    app.dependency_overrides[get_hybrid_retriever] = lambda: HappyStub()
    resp_ok = client.post("/api/v1/search", json={"query": "arbitration", "mode": "hybrid", "top_k": 5})
    assert resp_ok.status_code == 200
    body = resp_ok.json()
    assert body["total_results"] == 1
    assert body["results"][0]["physical_page_numbers"] == [2, 3]
