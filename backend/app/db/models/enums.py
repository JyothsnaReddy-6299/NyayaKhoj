"""Conservative domain enumerations for NyayaKhoj database models."""

from enum import StrEnum


class DocumentType(StrEnum):
    """Conservative document classification (defaults to UNKNOWN)."""

    FINAL_JUDGMENT = "final_judgment"
    INTERIM_ORDER = "interim_order"
    PROCEDURAL_ORDER = "procedural_order"
    UNKNOWN = "unknown"


class CommercialStatus(StrEnum):
    """Orthogonal commercial-dispute verification status."""

    CANDIDATE = "candidate"
    VERIFIED_COMMERCIAL = "verified_commercial"
    NON_COMMERCIAL = "non_commercial"
    UNVERIFIED = "unverified"


class ProcessingStatus(StrEnum):
    """Document ingestion lifecycle status."""

    PENDING = "pending"
    EXTRACTED = "extracted"
    CHUNKED = "chunked"
    FAILED = "failed"


class IngestionRunType(StrEnum):
    """Ingestion batch mode."""

    FULL = "full"
    INCREMENTAL = "incremental"
    REPARSE = "reparse"


class IngestionRunStatus(StrEnum):
    """Execution outcome of an ingestion run."""

    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL_FAILED = "partial_failed"
    FAILED = "failed"


class ExtractionMethod(StrEnum):
    """Source/method used to produce a document_metadata version."""

    PARQUET_SEED = "parquet_seed"
    DETERMINISTIC_RULES = "deterministic_rules"
    LLM_STRUCTURED = "llm_structured"
    HUMAN_CURATED = "human_curated"


class PageExtractionStatus(StrEnum):
    """Outcome of PyMuPDF text extraction for a single PDF page."""

    SUCCESS = "success"
    EMPTY = "empty"
    FAILED = "failed"


class CitationResolutionStatus(StrEnum):
    """Whether an extracted case citation resolved to a corpus document."""

    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"


class TreatmentType(StrEnum):
    """Evidence-grounded judicial treatment classification of a cited precedent."""

    FOLLOWED = "FOLLOWED"
    APPLIED = "APPLIED"
    AFFIRMED = "AFFIRMED"
    DISTINGUISHED = "DISTINGUISHED"
    DOUBTED = "DOUBTED"
    QUESTIONED = "QUESTIONED"
    OVERRULED = "OVERRULED"
    REVERSED = "REVERSED"
    REFERRED = "REFERRED"
    CITED_WITHOUT_TREATMENT = "CITED_WITHOUT_TREATMENT"
    UNCLEAR = "UNCLEAR"


class TreatmentAnalysisStatus(StrEnum):
    """Execution and verification status of a citation treatment record."""

    PENDING = "pending"
    COMPLETED = "completed"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    FAILED = "failed"
