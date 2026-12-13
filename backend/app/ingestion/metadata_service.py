"""Idempotent metadata enrichment service operating on ingested PostgreSQL documents."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models.document import Document
from app.db.models.document_metadata import DocumentMetadata
from app.db.models.enums import ExtractionMethod, ProcessingStatus
from app.db.repositories import (
    CitationRepository,
    DocumentMetadataRepository,
    DocumentPageRepository,
    DocumentRepository,
)
from app.ingestion.metadata_extractor import (
    EXTRACTOR_VERSION,
    ExtractedMetadataResult,
    extract_document_metadata,
)

logger = logging.getLogger(__name__)


@dataclass
class MetadataEnrichmentSummary:
    """Execution summary for deterministic metadata enrichment."""

    extractor_version: str = EXTRACTOR_VERSION
    dry_run: bool = False
    total_considered: int = 0
    docs_updated: int = 0
    docs_skipped_unchanged: int = 0
    docs_skipped_human_reviewed: int = 0
    docs_failed: int = 0
    document_type_counts: dict[str, int] = field(default_factory=dict)
    failures: list[dict[str, str]] = field(default_factory=list)


def _metadata_matches_current(
    document: Document,
    current_meta: DocumentMetadata | None,
    extracted: ExtractedMetadataResult,
) -> bool:
    """Return True if document and current DETERMINISTIC_RULES metadata already match extracted output."""
    if current_meta is None or current_meta.extraction_method != ExtractionMethod.DETERMINISTIC_RULES:
        return False

    if (document.court_name or None) != (extracted.court_name or document.court_name):
        return False
    if (document.bench_label or None) != (extracted.bench_label or document.bench_label):
        return False
    if (document.case_type or None) != (extracted.case_type or document.case_type):
        return False
    if (document.case_number or None) != (extracted.case_number or document.case_number):
        return False
    if document.extracted_order_date != (extracted.extracted_order_date or document.extracted_order_date):
        return False
    if (document.disposal_nature or None) != (extracted.disposal_nature or document.disposal_nature):
        return False
    if document.document_type != extracted.document_type:
        return False
    if (document.document_type_basis or None) != extracted.document_type_basis:
        return False

    return (
        list(current_meta.judges or []) == extracted.judges
        and list(current_meta.petitioners or []) == extracted.petitioners
        and list(current_meta.respondents or []) == extracted.respondents
        and dict(current_meta.advocates or {}) == extracted.advocates
        and list(current_meta.statutes_cited or []) == extracted.statutes_cited
        and list(current_meta.sections_cited or []) == extracted.sections_cited
        and list(current_meta.case_citations_mentioned or []) == extracted.case_citations_mentioned
        and list(current_meta.legal_issues or []) == extracted.legal_issues
        and (current_meta.dispute_category or None) == extracted.dispute_category
        and (current_meta.outcome_summary or None) == extracted.outcome_summary
    )


def enrich_document_in_session(
    session: Session,
    *,
    document_id: uuid.UUID,
    ingestion_run_id: uuid.UUID | None = None,
    force: bool = False,
    document: Document | None = None,
    pages: list[Any] | None = None,
) -> tuple[str, ExtractedMetadataResult | None]:
    """Enrich a single document inside an active session without touching passages or indexes.

    Returns a tuple of ``(outcome_status, extracted_result)`` where ``outcome_status`` is one of:
    ``"updated"``, ``"skipped_unchanged"``, ``"skipped_human_reviewed"``.
    """
    doc_repo = DocumentRepository(session)
    meta_repo = DocumentMetadataRepository(session)
    page_repo = DocumentPageRepository(session)
    cit_repo = CitationRepository(session)

    if document is None:
        document = doc_repo.get_by_id(document_id)
    if document is None:
        raise ValueError(f"Document {document_id} not found.")

    current_meta = meta_repo.get_current_for_document(document.id)
    if document.is_human_reviewed or (
        current_meta is not None and current_meta.extraction_method == ExtractionMethod.HUMAN_CURATED
    ):
        return ("skipped_human_reviewed", None)

    resolved_pages = pages if pages is not None else page_repo.list_by_document(document.id)
    citations = cit_repo.list_occurrences_by_source(document.id)
    extracted = extract_document_metadata(
        document,
        resolved_pages,
        current_metadata=current_meta,
        existing_citations=citations,
    )

    if not force and _metadata_matches_current(document, current_meta, extracted):
        return ("skipped_unchanged", extracted)

    doc_repo.update_extracted_metadata(
        document.id,
        court_name=extracted.court_name,
        bench_label=extracted.bench_label,
        case_type=extracted.case_type,
        case_number=extracted.case_number,
        extracted_order_date=extracted.extracted_order_date,
        disposal_nature=extracted.disposal_nature,
        document_type=extracted.document_type,
        document_type_basis=extracted.document_type_basis,
    )

    meta_repo.add_new_version(
        document_id=document.id,
        extraction_method=ExtractionMethod.DETERMINISTIC_RULES,
        ingestion_run_id=ingestion_run_id or document.latest_ingestion_run_id,
        confidence_score=extracted.confidence_score,
        field_provenance_json=extracted.field_provenance_json,
        judges=extracted.judges,
        petitioners=extracted.petitioners,
        respondents=extracted.respondents,
        advocates=extracted.advocates,
        statutes_cited=extracted.statutes_cited,
        sections_cited=extracted.sections_cited,
        case_citations_mentioned=extracted.case_citations_mentioned,
        legal_issues=extracted.legal_issues,
        dispute_category=extracted.dispute_category,
        outcome_summary=extracted.outcome_summary,
    )
    return ("updated", extracted)


class MetadataEnrichmentService:
    """Orchestrates safe, idempotent metadata extraction across ingested PostgreSQL documents."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        report_dir: Path | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._report_dir = report_dir

    def run(
        self,
        *,
        document_id: uuid.UUID | None = None,
        limit: int | None = None,
        force: bool = False,
        dry_run: bool = False,
    ) -> MetadataEnrichmentSummary:
        """Process eligible documents in isolated per-document transactions."""
        summary = MetadataEnrichmentSummary(dry_run=dry_run)

        with self._session_factory() as session:
            stmt = select(Document.id).order_by(Document.original_filename.asc())
            if document_id is not None:
                stmt = stmt.where(Document.id == document_id)
            else:
                stmt = stmt.where(
                    Document.processing_status.in_(
                        [ProcessingStatus.EXTRACTED, ProcessingStatus.CHUNKED]
                    )
                )
            if limit is not None and limit > 0:
                stmt = stmt.limit(limit)
            doc_ids = list(session.scalars(stmt).all())

        summary.total_considered = len(doc_ids)

        for doc_id in doc_ids:
            try:
                with self._session_factory() as session:
                    outcome, extracted = enrich_document_in_session(
                        session,
                        document_id=doc_id,
                        force=force,
                    )
                    if extracted is not None:
                        dt_key = extracted.document_type.value
                        summary.document_type_counts[dt_key] = (
                            summary.document_type_counts.get(dt_key, 0) + 1
                        )

                    if dry_run:
                        session.rollback()
                    else:
                        session.commit()

                    if outcome == "updated":
                        summary.docs_updated += 1
                    elif outcome == "skipped_human_reviewed":
                        summary.docs_skipped_human_reviewed += 1
                    else:
                        summary.docs_skipped_unchanged += 1
            except Exception as exc:
                summary.docs_failed += 1
                logger.exception("Failed extracting metadata for document %s", doc_id)
                summary.failures.append(
                    {
                        "document_id": str(doc_id),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

        if self._report_dir is not None and not dry_run:
            self._write_report(summary)

        return summary

    def _write_report(self, summary: MetadataEnrichmentSummary) -> None:
        assert self._report_dir is not None
        self._report_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._report_dir / "metadata_enrichment_latest.json"
        out_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
