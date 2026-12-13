"""FastAPI dependency providers."""

from functools import lru_cache

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.db.session import check_database_connection, get_session_factory
from app.generation.compare_service import DocumentComparisonService
from app.generation.qa_service import QAService
from app.generation.treatment_analyzer import TreatmentAnalysisService
from app.retrieval.bm25_index import BM25IndexManager
from app.retrieval.faiss_index import FaissIndexManager
from app.retrieval.hybrid_retriever import HybridRetriever


def get_app_settings() -> Settings:
    """Provide application settings."""
    return get_settings()


def get_db_health_status() -> tuple[str, str]:
    """Run database health check and return (status, safe_detail)."""
    return check_database_connection()


@lru_cache(maxsize=1)
def _get_bm25_manager(indexes_dir_str: str) -> BM25IndexManager:
    from pathlib import Path

    return BM25IndexManager(Path(indexes_dir_str) / "bm25")


@lru_cache(maxsize=1)
def _get_faiss_manager(indexes_dir_str: str) -> FaissIndexManager:
    from pathlib import Path

    return FaissIndexManager(Path(indexes_dir_str) / "faiss")


def get_hybrid_retriever(
    settings: Settings = Depends(get_app_settings),
) -> HybridRetriever:
    """Provide HybridRetriever wired to configured indexes and session factory."""
    indexes_dir_str = str(settings.indexes_dir)
    return HybridRetriever(
        settings=settings,
        session_factory=get_session_factory(),
        bm25_manager=_get_bm25_manager(indexes_dir_str),
        faiss_manager=_get_faiss_manager(indexes_dir_str),
    )


def get_qa_service(
    settings: Settings = Depends(get_app_settings),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
) -> QAService:
    """Provide QAService wired to existing HybridRetriever and PostgreSQL session factory."""
    return QAService(
        settings=settings,
        session_factory=get_session_factory(),
        retriever=retriever,
    )


def get_document_comparison_service(
    settings: Settings = Depends(get_app_settings),
) -> DocumentComparisonService:
    """Provide DocumentComparisonService scoped strictly to PostgreSQL documents."""
    return DocumentComparisonService(
        settings=settings,
        session_factory=get_session_factory(),
    )


def get_treatment_analysis_service(
    settings: Settings = Depends(get_app_settings),
) -> TreatmentAnalysisService:
    """Provide TreatmentAnalysisService scoped to resolved PostgreSQL citations."""
    return TreatmentAnalysisService(
        settings=settings,
        session_factory=get_session_factory(),
    )
