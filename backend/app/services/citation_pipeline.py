"""Batch and per-document orchestration for deterministic citation extraction & resolution."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models.document import Document
from app.db.models.document_metadata import DocumentMetadata
from app.db.models.enums import ProcessingStatus
from app.db.repositories.citation_repository import (
    CitationRepository,
    PreparedCitationRecord,
    compute_occurrence_hash,
)
from app.db.repositories.passage_repository import PassageRepository
from app.services.citation_extractor import extract_citations_for_document
from app.services.citation_resolver import CorpusCitationResolver, normalize_case_number_key

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CitationRunReport:
    """Summary metrics for a corpus or single-document citation extraction run."""

    documents_processed: int
    documents_skipped: int
    occurrences_extracted_new: int
    occurrences_reused: int
    occurrences_updated: int
    occurrences_removed_stale: int
    resolved_count: int
    unresolved_count: int
    edges_active: int
    unique_normalized_references: int


class CitationPipelineService:
    """Processes ingested documents into extracted_citations and citation_edges idempotently."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def process_documents(
        self,
        *,
        document_id: uuid.UUID | None = None,
    ) -> CitationRunReport:
        """Extract and resolve citations for all CHUNKED documents or one specified document."""
        with self._session_factory() as session:
            all_docs = list(
                session.scalars(
                    select(Document).order_by(Document.year.desc().nullslast(), Document.original_filename.asc())
                ).all()
            )
            current_metas = {
                meta.document_id: meta
                for meta in session.scalars(
                    select(DocumentMetadata).where(DocumentMetadata.is_current.is_(True))
                ).all()
            }

            if document_id is not None:
                target_docs = [d for d in all_docs if d.id == document_id]
                if not target_docs:
                    raise LookupError(f"Document {document_id} not found.")
            else:
                target_docs = all_docs

        resolver = CorpusCitationResolver(all_docs, current_metas)

        docs_processed = 0
        docs_skipped = 0
        new_cnt = 0
        reused_cnt = 0
        updated_cnt = 0
        removed_cnt = 0
        resolved_cnt = 0
        unresolved_cnt = 0
        edges_cnt = 0
        unique_refs: set[str] = set()

        for doc in target_docs:
            if doc.needs_ocr or doc.processing_status != ProcessingStatus.CHUNKED:
                docs_skipped += 1
                logger.info(
                    "Skipped citation extraction for %s (status=%s, needs_ocr=%s)",
                    doc.original_filename,
                    doc.processing_status.value,
                    doc.needs_ocr,
                )
                continue

            with self._session_factory() as session:
                passage_repo = PassageRepository(session)
                passages = passage_repo.list_by_document_with_provenance(doc.id)
                if not passages:
                    docs_skipped += 1
                    continue

                own_case_key = normalize_case_number_key(doc.case_number)
                raw_candidates = extract_citations_for_document(passages)

                prepared: list[PreparedCitationRecord] = []
                for cand in raw_candidates:
                    # Skip self-case-number procedural echoes matching the source document's own docket
                    if (
                        cand.citation_type == "case_number"
                        and own_case_key is not None
                        and normalize_case_number_key(cand.original_text) == own_case_key
                    ):
                        continue

                    resolution = resolver.resolve(
                        source_document_id=doc.id,
                        candidate=cand,
                    )
                    occ_hash = compute_occurrence_hash(
                        source_document_id=doc.id,
                        normalized_citation=cand.normalized_citation,
                        global_char_start=cand.global_char_start,
                    )
                    unique_refs.add(cand.normalized_citation)
                    prepared.append(
                        PreparedCitationRecord(
                            candidate=cand,
                            resolution=resolution,
                            occurrence_hash=occ_hash,
                        )
                    )

                cit_repo = CitationRepository(session)
                stats = cit_repo.sync_document_citations(
                    source_document_id=doc.id,
                    prepared=prepared,
                )
                session.commit()

                docs_processed += 1
                new_cnt += stats.extracted_new
                reused_cnt += stats.reused_unchanged
                updated_cnt += stats.updated
                removed_cnt += stats.removed_stale
                resolved_cnt += stats.resolved
                unresolved_cnt += stats.unresolved
                edges_cnt += stats.edges_active

        return CitationRunReport(
            documents_processed=docs_processed,
            documents_skipped=docs_skipped,
            occurrences_extracted_new=new_cnt,
            occurrences_reused=reused_cnt,
            occurrences_updated=updated_cnt,
            occurrences_removed_stale=removed_cnt,
            resolved_count=resolved_cnt,
            unresolved_count=unresolved_cnt,
            edges_active=edges_cnt,
            unique_normalized_references=len(unique_refs),
        )
