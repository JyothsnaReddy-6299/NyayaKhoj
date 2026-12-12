"""Hybrid retrieval package (BM25, FAISS semantic search, and RRF fusion)."""

from app.retrieval.bm25_index import BM25IndexManager, tokenize_legal_text
from app.retrieval.exceptions import IndexMissingError, IndexStaleError, RetrievalError
from app.retrieval.faiss_index import FaissIndexManager
from app.retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from app.retrieval.schemas import (
    IndexStatusInfo,
    RetrievalMode,
    RetrievalResponseData,
    RetrievalResultItem,
)

__all__ = [
    "BM25IndexManager",
    "FaissIndexManager",
    "HybridRetriever",
    "IndexMissingError",
    "IndexStaleError",
    "IndexStatusInfo",
    "RetrievalError",
    "RetrievalMode",
    "RetrievalResponseData",
    "RetrievalResultItem",
    "reciprocal_rank_fusion",
    "tokenize_legal_text",
]
