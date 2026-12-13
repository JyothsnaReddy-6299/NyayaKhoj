"""Repository for citation_treatments persistence, incremental resumption, and aggregation."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, joinedload

from app.db.models.citation_edge import CitationEdge
from app.db.models.citation_treatment import CitationTreatment
from app.db.models.enums import (
    CitationResolutionStatus,
    TreatmentAnalysisStatus,
    TreatmentType,
)
from app.db.models.extracted_citation import ExtractedCitation
from app.db.models.passage import Passage
from app.db.models.passage_page_span import PassagePageSpan
from app.generation.treatment_schemas import EdgeTreatmentSummary


def summarize_edge_treatments(
    *,
    edge: CitationEdge,
    occurrence_ids: list[uuid.UUID],
    treatments: list[CitationTreatment],
) -> EdgeTreatmentSummary:
    """Summarize verified occurrence treatments along one edge without hiding conflicting signals."""
    verified_rows = [
        t
        for t in treatments
        if t.analysis_status == TreatmentAnalysisStatus.COMPLETED and t.verification_passed
    ]
    insufficient_cnt = sum(
        1 for t in treatments if t.analysis_status == TreatmentAnalysisStatus.INSUFFICIENT_EVIDENCE
    )
    failed_cnt = sum(
        1 for t in treatments if t.analysis_status == TreatmentAnalysisStatus.FAILED
    )
    pending_explicit = sum(
        1 for t in treatments if t.analysis_status == TreatmentAnalysisStatus.PENDING
    )
    tracked_occ_ids = {t.extracted_citation_id for t in treatments}
    untracked_cnt = sum(1 for oid in occurrence_ids if oid not in tracked_occ_ids)
    pending_cnt = pending_explicit + untracked_cnt

    breakdown: dict[str, int] = {}
    for row in verified_rows:
        key = row.treatment_type.value
        breakdown[key] = breakdown.get(key, 0) + 1

    verified_types = sorted(breakdown.keys())
    substantive = [k for k in verified_types if k != TreatmentType.CITED_WITHOUT_TREATMENT.value]
    has_multiple = len(verified_types) > 1

    dominant: TreatmentType | None = None
    if len(verified_types) == 1:
        dominant = TreatmentType(verified_types[0])
    elif len(substantive) == 1 and len(verified_types) > 1:
        # e.g. substantive FOLLOWED + passing CITED_WITHOUT_TREATMENT in same judgment
        dominant = TreatmentType(substantive[0])

    total_occ = max(len(occurrence_ids), len(treatments), edge.mention_count)
    if verified_rows and pending_cnt == 0 and failed_cnt == 0:
        coverage = "completed"
    elif verified_rows:
        coverage = "partial"
    elif failed_cnt > 0:
        coverage = "failed"
    elif insufficient_cnt > 0 and pending_cnt == 0:
        coverage = "insufficient_evidence"
    else:
        coverage = "pending"

    return EdgeTreatmentSummary(
        edge_id=edge.id,
        source_document_id=edge.source_document_id,
        target_document_id=edge.target_document_id,
        total_resolved_occurrences=total_occ,
        verified_occurrence_count=len(verified_rows),
        insufficient_evidence_count=insufficient_cnt,
        failed_count=failed_cnt,
        pending_count=pending_cnt,
        treatment_breakdown=breakdown,
        verified_treatments=verified_types,
        has_multiple_treatments=has_multiple,
        dominant_treatment=dominant,
        analysis_coverage=coverage,
    )


class CitationTreatmentRepository:
    """Encapsulates all PostgreSQL reads and writes for citation_treatments."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get_by_extracted_citation_id(
        self,
        extracted_citation_id: uuid.UUID,
    ) -> CitationTreatment | None:
        stmt = select(CitationTreatment).where(
            CitationTreatment.extracted_citation_id == extracted_citation_id
        )
        return self._session.scalar(stmt)

    def load_resolved_citations(
        self,
        *,
        document_id: uuid.UUID | None = None,
        edge_id: uuid.UUID | None = None,
    ) -> list[ExtractedCitation]:
        """Load resolved citation occurrences with source/target docs, passage, and page spans."""
        stmt = (
            select(ExtractedCitation)
            .where(
                ExtractedCitation.resolution_status == CitationResolutionStatus.RESOLVED,
                ExtractedCitation.target_document_id.is_not(None),
                ExtractedCitation.source_document_id != ExtractedCitation.target_document_id,
            )
            .options(
                joinedload(ExtractedCitation.source_document),
                joinedload(ExtractedCitation.target_document),
                joinedload(ExtractedCitation.graph_edge),
                joinedload(ExtractedCitation.treatment),
                joinedload(ExtractedCitation.source_passage)
                .selectinload(Passage.page_spans)
                .joinedload(PassagePageSpan.document_page),
            )
            .order_by(ExtractedCitation.source_document_id.asc(), ExtractedCitation.char_start.asc())
        )
        if document_id is not None:
            stmt = stmt.where(
                or_(
                    ExtractedCitation.source_document_id == document_id,
                    ExtractedCitation.target_document_id == document_id,
                )
            )
        if edge_id is not None:
            stmt = stmt.where(ExtractedCitation.graph_edge_id == edge_id)
        return list(self._session.scalars(stmt).unique().all())

    def upsert_treatment(
        self,
        *,
        citation: ExtractedCitation,
        treatment_type: TreatmentType,
        analysis_status: TreatmentAnalysisStatus,
        source_passage_content_hash: str | None,
        source_page_numbers: list[int],
        evidence_quotation: str | None,
        rationale: str | None,
        confidence: float | None,
        model_provider: str | None,
        model_name: str | None,
        verification_passed: bool,
        rejection_reason: str | None,
        error_detail: str | None,
        analyzed_at: datetime | None,
    ) -> CitationTreatment:
        """Create or update the unique occurrence-level CitationTreatment record."""
        if citation.target_document_id is None:
            raise ValueError("Cannot store CitationTreatment without target_document_id.")
        if citation.source_document_id == citation.target_document_id:
            raise ValueError("Self-citation treatments are prohibited.")

        existing = self.get_by_extracted_citation_id(citation.id)
        if existing is None:
            record = CitationTreatment(
                extracted_citation_id=citation.id,
                citation_edge_id=citation.graph_edge_id,
                source_document_id=citation.source_document_id,
                target_document_id=citation.target_document_id,
                source_passage_id=citation.source_passage_id,
                source_passage_content_hash=source_passage_content_hash,
                source_page_numbers=list(source_page_numbers),
                treatment_type=treatment_type,
                analysis_status=analysis_status,
                evidence_quotation=evidence_quotation,
                rationale=rationale,
                confidence=confidence,
                model_provider=model_provider,
                model_name=model_name,
                verification_passed=verification_passed,
                rejection_reason=rejection_reason,
                error_detail=error_detail,
                analyzed_at=analyzed_at,
            )
            self._session.add(record)
            self._session.flush()
            return record

        existing.citation_edge_id = citation.graph_edge_id
        existing.source_document_id = citation.source_document_id
        existing.target_document_id = citation.target_document_id
        existing.source_passage_id = citation.source_passage_id
        existing.source_passage_content_hash = source_passage_content_hash
        existing.source_page_numbers = list(source_page_numbers)
        existing.treatment_type = treatment_type
        existing.analysis_status = analysis_status
        existing.evidence_quotation = evidence_quotation
        existing.rationale = rationale
        existing.confidence = confidence
        existing.model_provider = model_provider
        existing.model_name = model_name
        existing.verification_passed = verification_passed
        existing.rejection_reason = rejection_reason
        existing.error_detail = error_detail
        existing.analyzed_at = analyzed_at
        self._session.flush()
        return existing

    def list_for_document(
        self,
        document_id: uuid.UUID,
        *,
        treatment_type: TreatmentType | None = None,
        analysis_status: TreatmentAnalysisStatus | None = None,
    ) -> tuple[list[CitationTreatment], list[CitationTreatment]]:
        """Return (outgoing_treatments, incoming_treatments) for a corpus document."""
        base_opts = (
            joinedload(CitationTreatment.source_document),
            joinedload(CitationTreatment.target_document),
            joinedload(CitationTreatment.extracted_citation),
        )

        def _query(is_outgoing: bool) -> list[CitationTreatment]:
            col = (
                CitationTreatment.source_document_id
                if is_outgoing
                else CitationTreatment.target_document_id
            )
            stmt = (
                select(CitationTreatment)
                .where(col == document_id)
                .options(*base_opts)
                .order_by(CitationTreatment.created_at.asc(), CitationTreatment.id.asc())
            )
            if treatment_type is not None:
                stmt = stmt.where(CitationTreatment.treatment_type == treatment_type)
            if analysis_status is not None:
                stmt = stmt.where(CitationTreatment.analysis_status == analysis_status)
            return list(self._session.scalars(stmt).all())

        return (_query(True), _query(False))

    def list_for_edge(self, edge_id: uuid.UUID) -> list[CitationTreatment]:
        """Return all occurrence-level treatments belonging to a citation edge."""
        stmt = (
            select(CitationTreatment)
            .where(CitationTreatment.citation_edge_id == edge_id)
            .options(
                joinedload(CitationTreatment.source_document),
                joinedload(CitationTreatment.target_document),
                joinedload(CitationTreatment.extracted_citation),
            )
            .order_by(CitationTreatment.created_at.asc(), CitationTreatment.id.asc())
        )
        return list(self._session.scalars(stmt).all())

    def list_paginated(
        self,
        *,
        source_document_id: uuid.UUID | None = None,
        target_document_id: uuid.UUID | None = None,
        treatment_type: TreatmentType | None = None,
        analysis_status: TreatmentAnalysisStatus | None = None,
        verified_only: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[CitationTreatment], int]:
        """Query treatment records with optional filters and pagination."""
        stmt = (
            select(CitationTreatment)
            .options(
                joinedload(CitationTreatment.source_document),
                joinedload(CitationTreatment.target_document),
                joinedload(CitationTreatment.extracted_citation),
            )
            .order_by(CitationTreatment.updated_at.desc(), CitationTreatment.id.asc())
        )
        count_stmt = select(func.count(CitationTreatment.id))

        filters = []
        if source_document_id is not None:
            filters.append(CitationTreatment.source_document_id == source_document_id)
        if target_document_id is not None:
            filters.append(CitationTreatment.target_document_id == target_document_id)
        if treatment_type is not None:
            filters.append(CitationTreatment.treatment_type == treatment_type)
        if analysis_status is not None:
            filters.append(CitationTreatment.analysis_status == analysis_status)
        if verified_only:
            filters.append(CitationTreatment.verification_passed.is_(True))

        if filters:
            stmt = stmt.where(*filters)
            count_stmt = count_stmt.where(*filters)

        total = int(self._session.scalar(count_stmt) or 0)
        rows = list(self._session.scalars(stmt.offset(offset).limit(limit)).all())
        return (rows, total)

    def summarize_edges(self, edges: list[CitationEdge]) -> dict[uuid.UUID, EdgeTreatmentSummary]:
        """Compute non-collapsing treatment summaries for a batch of citation edges."""
        if not edges:
            return {}
        edge_ids = [edge.id for edge in edges]

        occ_rows = self._session.execute(
            select(ExtractedCitation.graph_edge_id, ExtractedCitation.id).where(
                ExtractedCitation.graph_edge_id.in_(edge_ids),
                ExtractedCitation.resolution_status == CitationResolutionStatus.RESOLVED,
            )
        ).all()
        occ_by_edge: dict[uuid.UUID, list[uuid.UUID]] = {eid: [] for eid in edge_ids}
        for edge_id, occ_id in occ_rows:
            if edge_id is not None:
                occ_by_edge.setdefault(edge_id, []).append(occ_id)

        treatment_rows = list(
            self._session.scalars(
                select(CitationTreatment).where(CitationTreatment.citation_edge_id.in_(edge_ids))
            ).all()
        )
        treatments_by_edge: dict[uuid.UUID, list[CitationTreatment]] = {eid: [] for eid in edge_ids}
        for row in treatment_rows:
            if row.citation_edge_id is not None:
                treatments_by_edge.setdefault(row.citation_edge_id, []).append(row)

        return {
            edge.id: summarize_edge_treatments(
                edge=edge,
                occurrence_ids=occ_by_edge.get(edge.id, []),
                treatments=treatments_by_edge.get(edge.id, []),
            )
            for edge in edges
        }

    def get_corpus_stats(self) -> dict[str, object]:
        """Return aggregate counts over resolved citation occurrences and treatment records."""
        total_resolved_occ = int(
            self._session.scalar(
                select(func.count(ExtractedCitation.id)).where(
                    ExtractedCitation.resolution_status == CitationResolutionStatus.RESOLVED,
                    ExtractedCitation.target_document_id.is_not(None),
                    ExtractedCitation.source_document_id != ExtractedCitation.target_document_id,
                )
            )
            or 0
        )

        status_rows = self._session.execute(
            select(CitationTreatment.analysis_status, func.count(CitationTreatment.id)).group_by(
                CitationTreatment.analysis_status
            )
        ).all()
        status_counts: dict[str, int] = {status_val.value: int(cnt) for status_val, cnt in status_rows}

        tracked_total = sum(status_counts.values())
        untracked_pending = max(0, total_resolved_occ - tracked_total)

        verified_type_rows = self._session.execute(
            select(CitationTreatment.treatment_type, func.count(CitationTreatment.id))
            .where(
                CitationTreatment.analysis_status == TreatmentAnalysisStatus.COMPLETED,
                CitationTreatment.verification_passed.is_(True),
            )
            .group_by(CitationTreatment.treatment_type)
        ).all()
        treatment_counts = {
            t_type.value: int(cnt) for t_type, cnt in verified_type_rows
        }

        return {
            "total_resolved_occurrences": total_resolved_occ,
            "completed_verified": status_counts.get(TreatmentAnalysisStatus.COMPLETED.value, 0),
            "insufficient_evidence": status_counts.get(
                TreatmentAnalysisStatus.INSUFFICIENT_EVIDENCE.value, 0
            ),
            "failed": status_counts.get(TreatmentAnalysisStatus.FAILED.value, 0),
            "pending": status_counts.get(TreatmentAnalysisStatus.PENDING.value, 0) + untracked_pending,
            "by_treatment_type": treatment_counts,
        }
