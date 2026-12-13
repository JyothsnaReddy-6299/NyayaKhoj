"""Repository for extracted_citations and citation_edges persistence and graph queries."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session, joinedload

from app.db.models.citation_edge import CitationEdge
from app.db.models.document import Document
from app.db.models.enums import CitationResolutionStatus
from app.db.models.extracted_citation import ExtractedCitation
from app.services.citation_extractor import EXTRACTION_METHOD, ExtractedCitationCandidate
from app.services.citation_resolver import ResolutionResult


def compute_occurrence_hash(
    *,
    source_document_id: uuid.UUID,
    normalized_citation: str,
    global_char_start: int,
) -> str:
    """Compute deterministic SHA-256 hash identifying one citation occurrence within a document."""
    payload = f"{source_document_id}|{normalized_citation}|{global_char_start}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class PreparedCitationRecord:
    """Extracted occurrence paired with its corpus-local resolution outcome."""

    candidate: ExtractedCitationCandidate
    resolution: ResolutionResult
    occurrence_hash: str


@dataclass(frozen=True)
class DocumentSyncStats:
    """Idempotent persistence counts for one processed document."""

    extracted_new: int
    reused_unchanged: int
    updated: int
    removed_stale: int
    resolved: int
    unresolved: int
    edges_active: int


class CitationRepository:
    """Encapsulates all SQL queries for extracted_citations and citation_edges."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def list_occurrences_by_source(self, source_document_id: uuid.UUID) -> list[ExtractedCitation]:
        stmt = (
            select(ExtractedCitation)
            .where(ExtractedCitation.source_document_id == source_document_id)
            .options(joinedload(ExtractedCitation.target_document))
            .order_by(ExtractedCitation.char_start.asc(), ExtractedCitation.created_at.asc())
        )
        return list(self._session.scalars(stmt).all())

    def list_incoming_occurrences(self, target_document_id: uuid.UUID) -> list[ExtractedCitation]:
        stmt = (
            select(ExtractedCitation)
            .where(
                ExtractedCitation.target_document_id == target_document_id,
                ExtractedCitation.resolution_status == CitationResolutionStatus.RESOLVED,
            )
            .options(joinedload(ExtractedCitation.source_document))
            .order_by(ExtractedCitation.created_at.desc(), ExtractedCitation.char_start.asc())
        )
        return list(self._session.scalars(stmt).all())

    def sync_document_citations(
        self,
        *,
        source_document_id: uuid.UUID,
        prepared: list[PreparedCitationRecord],
    ) -> DocumentSyncStats:
        """Idempotently reconcile extracted_citations and citation_edges for a source document."""
        incoming_hashes = {item.occurrence_hash for item in prepared}

        # Group resolved occurrences by target_document_id (defending against self-citation)
        edges_payload: dict[uuid.UUID, list[PreparedCitationRecord]] = {}
        for item in prepared:
            tid = item.resolution.target_document_id
            if (
                item.resolution.resolution_status == CitationResolutionStatus.RESOLVED.value
                and tid is not None
                and tid != source_document_id
            ):
                edges_payload.setdefault(tid, []).append(item)

        existing_edges = {
            edge.target_document_id: edge
            for edge in self._session.scalars(
                select(CitationEdge).where(CitationEdge.source_document_id == source_document_id)
            ).all()
        }

        edge_by_target: dict[uuid.UUID, CitationEdge] = {}
        for target_id, group in edges_payload.items():
            norm_citations = sorted({g.candidate.normalized_citation for g in group})
            page_numbers = sorted(
                {int(p) for g in group for p in g.candidate.source_page_numbers}
            )
            methods = sorted(
                {g.resolution.resolution_method for g in group if g.resolution.resolution_method}
            )
            method = methods[0] if len(methods) == 1 else "multi_signal"
            max_conf = max(g.resolution.confidence for g in group)

            existing_edge = existing_edges.get(target_id)
            if existing_edge is not None:
                existing_edge.mention_count = len(group)
                existing_edge.normalized_citations = norm_citations
                existing_edge.source_page_numbers = page_numbers
                existing_edge.resolution_method = method
                existing_edge.confidence = max_conf
                edge_by_target[target_id] = existing_edge
            else:
                edge = CitationEdge(
                    source_document_id=source_document_id,
                    target_document_id=target_id,
                    mention_count=len(group),
                    normalized_citations=norm_citations,
                    source_page_numbers=page_numbers,
                    resolution_method=method,
                    confidence=max_conf,
                )
                self._session.add(edge)
                edge_by_target[target_id] = edge

        # Delete obsolete edges no longer supported by current occurrences
        obsolete_edge_ids = [
            edge.id
            for target_id, edge in existing_edges.items()
            if target_id not in edges_payload
        ]
        if obsolete_edge_ids:
            self._session.execute(
                delete(CitationEdge).where(CitationEdge.id.in_(obsolete_edge_ids))
            )

        self._session.flush()

        existing_occurrences = {
            occ.occurrence_hash: occ
            for occ in self._session.scalars(
                select(ExtractedCitation).where(
                    ExtractedCitation.source_document_id == source_document_id
                )
            ).all()
        }

        stale_occ_hashes = [
            oh for oh in existing_occurrences if oh not in incoming_hashes
        ]
        if stale_occ_hashes:
            self._session.execute(
                delete(ExtractedCitation).where(
                    ExtractedCitation.source_document_id == source_document_id,
                    ExtractedCitation.occurrence_hash.in_(stale_occ_hashes),
                )
            )

        extracted_new = 0
        reused_unchanged = 0
        updated = 0
        resolved_cnt = 0
        unresolved_cnt = 0

        for item in prepared:
            cand = item.candidate
            res = item.resolution
            target_id = res.target_document_id
            if target_id == source_document_id:
                target_id = None
            status_enum = (
                CitationResolutionStatus.RESOLVED
                if target_id is not None
                and res.resolution_status == CitationResolutionStatus.RESOLVED.value
                else CitationResolutionStatus.UNRESOLVED
            )
            edge = edge_by_target.get(target_id) if target_id is not None else None
            edge_id = edge.id if edge is not None else None
            res_method = res.resolution_method if status_enum == CitationResolutionStatus.RESOLVED else None

            if status_enum == CitationResolutionStatus.RESOLVED:
                resolved_cnt += 1
            else:
                unresolved_cnt += 1

            existing = existing_occurrences.get(item.occurrence_hash)
            if existing is not None:
                changed = (
                    existing.target_document_id != target_id
                    or existing.graph_edge_id != edge_id
                    or existing.resolution_status != status_enum
                    or existing.resolution_method != res_method
                    or existing.source_passage_id != cand.source_passage_id
                    or existing.source_page_numbers != cand.source_page_numbers
                    or existing.cited_case_title != cand.cited_case_title
                    or existing.context_excerpt != cand.context_excerpt
                )
                if changed:
                    existing.target_document_id = target_id
                    existing.graph_edge_id = edge_id
                    existing.source_passage_id = cand.source_passage_id
                    existing.source_page_numbers = cand.source_page_numbers
                    existing.cited_case_title = cand.cited_case_title
                    existing.context_excerpt = cand.context_excerpt
                    existing.resolution_status = status_enum
                    existing.resolution_method = res_method
                    existing.confidence = res.confidence
                    updated += 1
                else:
                    reused_unchanged += 1
            else:
                occ = ExtractedCitation(
                    source_document_id=source_document_id,
                    target_document_id=target_id,
                    graph_edge_id=edge_id,
                    source_passage_id=cand.source_passage_id,
                    original_citation_text=cand.original_text,
                    normalized_citation=cand.normalized_citation,
                    citation_type=cand.citation_type,
                    cited_case_title=cand.cited_case_title,
                    source_page_numbers=cand.source_page_numbers,
                    context_excerpt=cand.context_excerpt,
                    char_start=cand.global_char_start,
                    occurrence_hash=item.occurrence_hash,
                    resolution_status=status_enum,
                    resolution_method=res_method,
                    extraction_method=EXTRACTION_METHOD,
                    confidence=res.confidence,
                )
                self._session.add(occ)
                extracted_new += 1

        self._session.flush()
        return DocumentSyncStats(
            extracted_new=extracted_new,
            reused_unchanged=reused_unchanged,
            updated=updated,
            removed_stale=len(stale_occ_hashes),
            resolved=resolved_cnt,
            unresolved=unresolved_cnt,
            edges_active=len(edge_by_target),
        )

    def query_graph(
        self,
        *,
        document_id: uuid.UUID | None = None,
        court: str | None = None,
        year: int | None = None,
        limit: int = 50,
    ) -> dict[str, object]:
        """Return bounded citation graph nodes, resolved edges, and corpus citation stats."""
        doc_stmt = select(Document).order_by(Document.year.desc().nullslast(), Document.original_filename.asc())
        if document_id is not None:
            # First ensure focus document + neighbors; fetch focus doc first
            doc_stmt = doc_stmt.where(Document.id == document_id)
        else:
            if court is not None and court.strip():
                doc_stmt = doc_stmt.where(func.lower(Document.court_name) == court.strip().lower())
            if year is not None:
                doc_stmt = doc_stmt.where(Document.year == year)
            doc_stmt = doc_stmt.limit(limit)

        seed_docs = list(self._session.scalars(doc_stmt).all())
        seed_ids = [d.id for d in seed_docs]

        edges: list[CitationEdge] = []
        if document_id is not None and seed_ids:
            edge_stmt = (
                select(CitationEdge)
                .where(
                    or_(
                        CitationEdge.source_document_id == document_id,
                        CitationEdge.target_document_id == document_id,
                    )
                )
                .options(
                    joinedload(CitationEdge.source_document),
                    joinedload(CitationEdge.target_document),
                )
                .order_by(CitationEdge.mention_count.desc())
                .limit(limit)
            )
            edges = list(self._session.scalars(edge_stmt).all())
        elif seed_ids:
            edge_stmt = (
                select(CitationEdge)
                .where(
                    or_(
                        CitationEdge.source_document_id.in_(seed_ids),
                        CitationEdge.target_document_id.in_(seed_ids),
                    )
                )
                .options(
                    joinedload(CitationEdge.source_document),
                    joinedload(CitationEdge.target_document),
                )
                .order_by(CitationEdge.mention_count.desc())
                .limit(limit)
            )
            edges = list(self._session.scalars(edge_stmt).all())

        nodes_by_id: dict[uuid.UUID, Document] = {d.id: d for d in seed_docs}
        for edge in edges:
            if edge.source_document_id not in nodes_by_id and len(nodes_by_id) < limit * 2:
                nodes_by_id[edge.source_document_id] = edge.source_document
            if edge.target_document_id not in nodes_by_id and len(nodes_by_id) < limit * 2:
                nodes_by_id[edge.target_document_id] = edge.target_document

        # Aggregate outgoing/incoming citation counts for included nodes from PostgreSQL
        node_ids = list(nodes_by_id.keys())
        outgoing_counts: dict[uuid.UUID, int] = {}
        incoming_counts: dict[uuid.UUID, int] = {}
        unresolved_counts: dict[uuid.UUID, int] = {}
        if node_ids:
            for doc_id, cnt in self._session.execute(
                select(ExtractedCitation.source_document_id, func.count(ExtractedCitation.id))
                .where(ExtractedCitation.source_document_id.in_(node_ids))
                .group_by(ExtractedCitation.source_document_id)
            ).all():
                outgoing_counts[doc_id] = int(cnt)

            for doc_id, cnt in self._session.execute(
                select(ExtractedCitation.source_document_id, func.count(ExtractedCitation.id))
                .where(
                    ExtractedCitation.source_document_id.in_(node_ids),
                    ExtractedCitation.resolution_status == CitationResolutionStatus.UNRESOLVED,
                )
                .group_by(ExtractedCitation.source_document_id)
            ).all():
                unresolved_counts[doc_id] = int(cnt)

            for doc_id, cnt in self._session.execute(
                select(ExtractedCitation.target_document_id, func.count(ExtractedCitation.id))
                .where(
                    ExtractedCitation.target_document_id.in_(node_ids),
                    ExtractedCitation.resolution_status == CitationResolutionStatus.RESOLVED,
                )
                .group_by(ExtractedCitation.target_document_id)
            ).all():
                if doc_id is not None:
                    incoming_counts[doc_id] = int(cnt)

        total_occ = int(self._session.scalar(select(func.count(ExtractedCitation.id))) or 0)
        resolved_occ = int(
            self._session.scalar(
                select(func.count(ExtractedCitation.id)).where(
                    ExtractedCitation.resolution_status == CitationResolutionStatus.RESOLVED
                )
            )
            or 0
        )
        unresolved_occ = total_occ - resolved_occ
        unique_refs = int(
            self._session.scalar(select(func.count(func.distinct(ExtractedCitation.normalized_citation))))
            or 0
        )
        total_edges = int(self._session.scalar(select(func.count(CitationEdge.id))) or 0)

        return {
            "nodes": list(nodes_by_id.values()),
            "edges": edges,
            "outgoing_counts": outgoing_counts,
            "incoming_counts": incoming_counts,
            "unresolved_counts": unresolved_counts,
            "stats": {
                "total_occurrences": total_occ,
                "unique_normalized_references": unique_refs,
                "resolved_occurrences": resolved_occ,
                "unresolved_occurrences": unresolved_occ,
                "total_edges": total_edges,
            },
        }
