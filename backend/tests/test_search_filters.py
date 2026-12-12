"""Focused tests for pre-ranking legal metadata filters, dynamic facets, and Search/QA parity."""

from __future__ import annotations

import json
import uuid
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.deps import get_hybrid_retriever, get_qa_service
from app.api.v1.search import get_search_session_factory
from app.core.config import Settings, clear_settings_cache
from app.db.models.enums import CommercialStatus, DocumentType
from app.db.repositories import DocumentRepository, PassageRepository
from app.db.session import get_engine
from app.generation.qa_service import QAService
from app.generation.schemas import LLMRawAnswer
from app.main import create_app
from app.retrieval.bm25_index import BM25IndexManager, tokenize_legal_text
from app.retrieval.embeddings.base import EmbeddingProvider
from app.retrieval.faiss_index import FaissIndexManager
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.schemas import RetrievalResponseData, SearchFilters


@dataclass
class _StubDoc:
    id: uuid.UUID
    original_filename: str
    local_filename: str
    court_name: str | None
    year: int | None
    bench_label: str | None
    aws_bench: str | None
    document_type: DocumentType
    commercial_status: CommercialStatus


@dataclass
class _StubPage:
    page_number: int


@dataclass
class _StubSpan:
    document_page: _StubPage


@dataclass
class _StubPassage:
    id: int
    content: str
    document: _StubDoc
    page_spans: list[_StubSpan]


def _build_local_bm25_and_faiss(
    tmp_path: Path,
    passages: list[tuple[int, str, list[float]]],
    corpus_checksum: str = "abc12345" * 8,
) -> tuple[BM25IndexManager, FaissIndexManager]:
    bm25_dir = tmp_path / "bm25"
    faiss_dir = tmp_path / "faiss"
    bm25_dir.mkdir(parents=True)
    faiss_dir.mkdir(parents=True)

    passage_ids = [pid for pid, _, _ in passages]
    tokenized_corpus = [tokenize_legal_text(text) for _, text, _ in passages]
    bm25_manifest = {
        "index_type": "bm25",
        "index_version": "bm25_test_v1",
        "tokenizer_version": "legal-alnum-v1",
        "passage_count": len(passages),
        "corpus_checksum": corpus_checksum,
        "created_at": "2026-12-12T00:00:00Z",
    }
    (bm25_dir / "manifest.json").write_text(json.dumps(bm25_manifest), encoding="utf-8")
    (bm25_dir / "bm25_corpus.json").write_text(
        json.dumps(
            {
                "index_version": "bm25_test_v1",
                "passage_ids": passage_ids,
                "tokenized_corpus": tokenized_corpus,
            }
        ),
        encoding="utf-8",
    )

    dim = len(passages[0][2])
    matrix = np.asarray([vec for _, _, vec in passages], dtype=np.float32)
    faiss.normalize_L2(matrix)
    id_index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    id_index.add_with_ids(matrix, np.asarray(passage_ids, dtype=np.int64))
    faiss.write_index(id_index, str(faiss_dir / "index.faiss"))
    faiss_manifest = {
        "index_type": "faiss",
        "index_version": "faiss_test_v1",
        "embedding_provider": "gemini",
        "embedding_model": "gemini-embedding-001",
        "embedding_dim": dim,
        "passage_count": len(passages),
        "corpus_checksum": corpus_checksum,
        "created_at": "2026-12-12T00:00:00Z",
    }
    (faiss_dir / "manifest.json").write_text(json.dumps(faiss_manifest), encoding="utf-8")

    return (BM25IndexManager(bm25_dir), FaissIndexManager(faiss_dir))


class _FixedEmbeddingProvider(EmbeddingProvider):
    provider_name = "gemini"
    model_name = "gemini-embedding-001"
    dimensions = 4

    def __init__(self, query_vec: list[float], *, forbid_calls: bool = False) -> None:
        self._query_vec = np.asarray(query_vec, dtype=np.float32)
        self._forbid_calls = forbid_calls
        self.query_calls = 0

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        if self._forbid_calls:
            raise AssertionError("embed_query() must not be called when eligible ID set is empty.")
        self.query_calls += 1
        return self._query_vec


def test_bm25_and_faiss_pre_ranking_and_no_filter_parity(monkeypatch, tmp_path: Path) -> None:
    passages_spec = [
        (10, "Section 34 arbitral award patent illegality high rank", [1.0, 0.0, 0.0, 0.0]),
        (20, "Arbitral award challenge Section 34 second corpus match", [0.8, 0.6, 0.0, 0.0]),
        (30, "Arbitral award Section 34 Madras High Court order", [0.5, 0.85, 0.0, 0.0]),
        (40, "Unrelated customs duty assessment notice without arbitration", [0.0, 0.0, 1.0, 0.0]),
    ]
    bm25_mgr, faiss_mgr = _build_local_bm25_and_faiss(tmp_path, passages_spec)
    checksum = "abc12345" * 8

    doc_delhi = _StubDoc(
        id=uuid.uuid4(),
        original_filename="DLHC_2024.pdf",
        local_filename="2024_dhcdb_DLHC_2024.pdf",
        court_name="High Court of Delhi",
        year=2024,
        bench_label="Delhi",
        aws_bench="dhcdb",
        document_type=DocumentType.UNKNOWN,
        commercial_status=CommercialStatus.CANDIDATE,
    )
    doc_madras = _StubDoc(
        id=uuid.uuid4(),
        original_filename="HCMA_2025.pdf",
        local_filename="2025_hc_cis_mas_HCMA_2025.pdf",
        court_name="Madras High Court",
        year=2025,
        bench_label="Madras",
        aws_bench="hc_cis_mas",
        document_type=DocumentType.UNKNOWN,
        commercial_status=CommercialStatus.UNVERIFIED,
    )
    stub_passages = {
        10: _StubPassage(10, passages_spec[0][1], doc_delhi, [_StubSpan(_StubPage(1))]),
        20: _StubPassage(20, passages_spec[1][1], doc_delhi, [_StubSpan(_StubPage(2))]),
        30: _StubPassage(30, passages_spec[2][1], doc_madras, [_StubSpan(_StubPage(3))]),
        40: _StubPassage(40, passages_spec[3][1], doc_delhi, [_StubSpan(_StubPage(4))]),
    }

    class _FakePassageRepo:
        def __init__(self, _session) -> None:
            pass

        def compute_corpus_checksum(self):
            return (checksum, len(passages_spec))

        def resolve_filtered_passage_ids(self, filters: SearchFilters | None):
            if filters is None or filters.is_empty():
                return None
            if filters.courts == ["Madras High Court"]:
                return {30}
            if filters.courts == ["Bombay High Court"]:
                return set()
            return {10, 20, 30}

        def get_by_ids_with_provenance(self, ids: list[int]):
            return {pid: stub_passages[pid] for pid in ids if pid in stub_passages}

    monkeypatch.setattr("app.retrieval.bm25_index.PassageRepository", _FakePassageRepo)
    monkeypatch.setattr("app.retrieval.faiss_index.PassageRepository", _FakePassageRepo)
    monkeypatch.setattr("app.retrieval.hybrid_retriever.PassageRepository", _FakePassageRepo)

    session_factory = lambda: nullcontext(object())  # noqa: E731

    # 1. No-filter parity: global top-1 is passage 10 across BM25, FAISS, and Hybrid
    bm25_none, _ = bm25_mgr.search("Section 34 patent illegality", top_k=1, session_factory=session_factory)
    assert [pid for pid, _ in bm25_none] == [10]

    faiss_none, _ = faiss_mgr.search(
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        top_k=1,
        session_factory=session_factory,
        expected_provider="gemini",
        expected_model="gemini-embedding-001",
        expected_dim=4,
    )
    assert [pid for pid, _ in faiss_none] == [10]

    # 2. Pre-ranking filtering: excluding passage 10 returns lower-ranked passage 30 at top_k=1
    bm25_filtered, _ = bm25_mgr.search(
        "Section 34",
        top_k=1,
        session_factory=session_factory,
        allowed_passage_ids={30},
    )
    assert [pid for pid, _ in bm25_filtered] == [30]

    faiss_filtered, _ = faiss_mgr.search(
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        top_k=1,
        session_factory=session_factory,
        expected_provider="gemini",
        expected_model="gemini-embedding-001",
        expected_dim=4,
        allowed_passage_ids={20, 30},
    )
    # Closest among {20, 30} to [1,0,0,0] is passage 20 (cos=0.8), proving IDSelectorBatch ran BEFORE top-1 cutoff
    assert [pid for pid, _ in faiss_filtered] == [20]

    # 3. HybridRetriever parity with empty SearchFilters vs None, plus pre-filtered Hybrid RRF
    provider = _FixedEmbeddingProvider([1.0, 0.0, 0.0, 0.0])
    retriever = HybridRetriever(
        settings=Settings(_env_file=None),
        session_factory=session_factory,
        bm25_manager=bm25_mgr,
        faiss_manager=faiss_mgr,
        embedding_provider_factory=lambda _s: provider,
    )
    res_none = retriever.search(query="Section 34", mode="hybrid", top_k=3, filters=None)
    res_empty = retriever.search(query="Section 34", mode="hybrid", top_k=3, filters=SearchFilters())
    assert [r.passage_id for r in res_none.results] == [r.passage_id for r in res_empty.results]
    assert res_none.results[0].passage_id == 10

    res_madras = retriever.search(
        query="Section 34",
        mode="hybrid",
        top_k=1,
        filters=SearchFilters(courts=["Madras High Court"]),
    )
    assert [r.passage_id for r in res_madras.results] == [30]
    assert res_madras.results[0].court == "Madras High Court"

    # 4. Empty eligible ID set must return [] WITHOUT invoking Gemini embed_query()
    forbid_provider = _FixedEmbeddingProvider([1.0, 0.0, 0.0, 0.0], forbid_calls=True)
    retriever_no_embed = HybridRetriever(
        settings=Settings(_env_file=None),
        session_factory=session_factory,
        bm25_manager=bm25_mgr,
        faiss_manager=faiss_mgr,
        embedding_provider_factory=lambda _s: forbid_provider,
    )
    res_zero = retriever_no_embed.search(
        query="Section 34",
        mode="hybrid",
        top_k=5,
        filters=SearchFilters(courts=["Bombay High Court"]),
    )
    assert res_zero.results == []
    assert res_zero.index_metadata["eligible_passage_count"] == 0
    assert forbid_provider.query_calls == 0


def test_postgresql_repository_filters_nulls_enums_wildcards_and_facets() -> None:
    """Verify real PostgreSQL filter SQL (NULLs, UNKNOWN/UNVERIFIED, wildcards, facets) inside rolled-back tx."""
    clear_settings_cache()
    settings = Settings()
    if not settings.get_database_url():
        pytest.skip("DATABASE_URL not configured.")

    engine = get_engine()
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            session = Session(bind=conn)
            doc_repo = DocumentRepository(session)
            passage_repo = PassageRepository(session)

            # Insert controlled temporary documents (rolled back cleanly after assertions)
            d_null_court = doc_repo.create_document(
                original_filename="test_100%_null_doc.pdf",
                local_filename="test_100_null.pdf",
                relative_path=f"test/{uuid.uuid4()}.pdf",
                sha256_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                file_size_bytes=123,
                court_name=None,
                year=None,
                bench_label=None,
                aws_bench=None,
                document_type=DocumentType.INTERIM_ORDER,
                commercial_status=CommercialStatus.UNVERIFIED,
            )
            d_plain = doc_repo.create_document(
                original_filename="test_100X_plain_doc.pdf",
                local_filename="test_100x_plain.pdf",
                relative_path=f"test/{uuid.uuid4()}.pdf",
                sha256_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                file_size_bytes=123,
                court_name="Test High Court",
                year=2023,
                bench_label=None,
                aws_bench="fallback_bench",
                document_type=DocumentType.UNKNOWN,
                commercial_status=CommercialStatus.UNVERIFIED,
            )
            session.flush()

            p_null = passage_repo.create_passage_with_spans(
                document_id=d_null_court.id,
                content="Temporary passage with NULL court",
                content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                chunk_index=0,
                start_char=0,
                end_char=33,
                spans=[],
            )
            p_plain = passage_repo.create_passage_with_spans(
                document_id=d_plain.id,
                content="Temporary passage with fallback aws_bench and UNVERIFIED status",
                content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                chunk_index=0,
                start_char=0,
                end_char=63,
                spans=[],
            )
            session.flush()

            # 1. None / empty filter -> returns None
            assert passage_repo.resolve_filtered_passage_ids(None) is None
            assert passage_repo.resolve_filtered_passage_ids(SearchFilters()) is None

            # 2. Specific court/year filter excludes NULL court/year document
            res_court = passage_repo.resolve_filtered_passage_ids(
                SearchFilters(courts=["Test High Court"], years=[2023])
            )
            assert res_court == {p_plain.id}
            assert p_null.id not in res_court

            # 3. Bench filter matches aws_bench fallback when bench_label is None
            res_bench = passage_repo.resolve_filtered_passage_ids(
                SearchFilters(benches=["fallback_bench"])
            )
            assert res_bench == {p_plain.id}

            # 4. Explicit UNKNOWN + UNVERIFIED enum selection works; AND across categories
            res_enum = passage_repo.resolve_filtered_passage_ids(
                SearchFilters(
                    document_types=[DocumentType.UNKNOWN],
                    commercial_statuses=[CommercialStatus.UNVERIFIED],
                )
            )
            assert res_enum is not None
            assert p_plain.id in res_enum
            assert p_null.id not in res_enum  # d_null_court has INTERIM_ORDER, not UNKNOWN

            # 5. Filename wildcard escaping: "100%" must match "test_100%_null_doc.pdf" ONLY, not "test_100X_plain_doc.pdf"
            res_pct = passage_repo.resolve_filtered_passage_ids(
                SearchFilters(filename_contains="100%")
            )
            assert res_pct == {p_null.id}

            res_underscore = passage_repo.resolve_filtered_passage_ids(
                SearchFilters(filename_contains="100%_null")
            )
            assert res_underscore == {p_null.id}

            # 6. Dynamic facets reflect live database values + missing_counts without fabricating values
            facets = doc_repo.get_filter_facets()
            assert facets["missing_counts"]["court"] >= 1
            assert facets["missing_counts"]["year"] >= 1
            assert facets["missing_counts"]["bench"] >= 1
            court_names = {item["value"] for item in facets["courts"]}
            assert "Test High Court" in court_names
            comm_vals = {item["value"] for item in facets["commercial_statuses"]}
            assert "unverified" in comm_vals
        finally:
            trans.rollback()


def test_search_and_qa_share_identical_filters_and_facets_endpoint() -> None:
    clear_settings_cache()
    recorded_search_filters: list[SearchFilters | None] = []
    recorded_qa_filters: list[SearchFilters | None] = []

    class _RecordingRetriever:
        def search(self, *, query: str, mode: str = "hybrid", top_k: int = 5, filters=None):
            recorded_search_filters.append(filters)
            return RetrievalResponseData(
                query=query,
                mode=mode,  # type: ignore[arg-type]
                top_k=top_k,
                timing_ms=1.5,
                index_metadata={},
                results=[],
                filters=filters,
            )

    class _FakeGroqClient:
        model_name = "fake-groq-model"
        max_tokens = 512

        def generate_answer(self, _messages):
            return LLMRawAnswer(
                answer="Unused",
                abstained=True,
                limitations=["None"],
                confidence="low",
            )

    class _RecordingQAService(QAService):
        def answer_question(
            self,
            *,
            question: str,
            retrieval_mode="hybrid",
            top_k: int = 3,
            allow_bm25_fallback: bool = False,
            session_id=None,
            filters=None,
        ):
            recorded_qa_filters.append(filters)
            return super().answer_question(
                question=question,
                retrieval_mode=retrieval_mode,
                top_k=top_k,
                allow_bm25_fallback=allow_bm25_fallback,
                session_id=session_id,
                filters=filters,
            )

    rec_retriever = _RecordingRetriever()
    qa_svc = _RecordingQAService(
        settings=Settings(_env_file=None, GROQ_API_KEY="test-key"),
        session_factory=lambda: nullcontext(object()),  # type: ignore[arg-type]
        retriever=rec_retriever,  # type: ignore[arg-type]
        groq_client_factory=lambda _s: _FakeGroqClient(),  # type: ignore[return-value,arg-type]
    )
    qa_svc._persist_turn = lambda **_kw: (uuid.uuid4(), uuid.uuid4())  # type: ignore[method-assign]

    app = create_app()
    app.dependency_overrides[get_hybrid_retriever] = lambda: rec_retriever
    app.dependency_overrides[get_qa_service] = lambda: qa_svc
    app.dependency_overrides[get_search_session_factory] = lambda: (lambda: nullcontext(object()))

    # Mock DocumentRepository.get_filter_facets for isolated HTTP facets check
    from app.api.v1 import search as search_api_module

    orig_repo = search_api_module.DocumentRepository

    class _FakeFacetRepo:
        def __init__(self, _s) -> None:
            pass

        def get_filter_facets(self):
            return {
                "total_documents": 30,
                "courts": [{"value": "High Court of Delhi", "document_count": 18}],
                "years": [{"value": 2024, "document_count": 17}],
                "benches": [{"value": "Delhi", "document_count": 18}],
                "document_types": [{"value": "unknown", "document_count": 30}],
                "commercial_statuses": [{"value": "candidate", "document_count": 30}],
                "missing_counts": {"court": 0, "year": 0, "bench": 0},
            }

    search_api_module.DocumentRepository = _FakeFacetRepo  # type: ignore[misc]
    try:
        client = TestClient(app)

        facets_resp = client.get("/api/v1/search/filters")
        assert facets_resp.status_code == 200
        assert facets_resp.json()["total_documents"] == 30
        assert facets_resp.json()["courts"][0]["value"] == "High Court of Delhi"

        filter_payload = {
            "courts": ["High Court of Delhi"],
            "years": [2024],
            "document_types": ["unknown"],
            "commercial_statuses": ["candidate"],
            "filename_contains": "DLHC",
        }
        search_resp = client.post(
            "/api/v1/search",
            json={"query": "Section 34", "mode": "hybrid", "top_k": 3, "filters": filter_payload},
        )
        assert search_resp.status_code == 200
        assert search_resp.json()["filters"]["courts"] == ["High Court of Delhi"]

        qa_resp = client.post(
            "/api/v1/qa",
            json={
                "question": "What are the Section 34 grounds?",
                "retrieval_mode": "hybrid",
                "top_k": 3,
                "filters": filter_payload,
            },
        )
        assert qa_resp.status_code == 200
        qa_body = qa_resp.json()
        assert qa_body["abstained"] is True
        assert qa_body["filters"]["courts"] == ["High Court of Delhi"]
        assert "Active legal metadata filters restricted the eligible corpus." in qa_body["limitations"]

        # Both Search and QA propagated identical filters into HybridRetriever.search
        assert len(recorded_search_filters) == 2
        assert recorded_search_filters[0] == recorded_qa_filters[0]
        assert recorded_search_filters[1] == recorded_search_filters[0]
    finally:
        search_api_module.DocumentRepository = orig_repo  # type: ignore[misc]
