"""Retrieval domain exceptions."""


class RetrievalError(RuntimeError):
    """Base exception for retrieval failures."""


class IndexMissingError(RetrievalError):
    """Raised when a required BM25 or FAISS index file/manifest is missing."""


class IndexStaleError(RetrievalError):
    """Raised when an index manifest does not match PostgreSQL corpus or embedding config."""
