"""Repository for passages and passage_page_spans persistence."""

from __future__ import annotations

import hashlib
import uuid
from typing import TYPE_CHECKING

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, joinedload, selectinload

from app.db.models.document import Document
from app.db.models.passage import Passage
from app.db.models.passage_page_span import PassagePageSpan
from app.db.repositories.base import BaseRepository

if TYPE_CHECKING:
    from app.retrieval.schemas import SearchFilters


def _escape_like_pattern(term: str) -> str:
    """Escape SQL LIKE wildcards ('%', '_') and the escape backslash itself."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class PassageRepository(BaseRepository[Passage]):
    """Encapsulates all SQL queries for passages and passage_page_spans."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Passage)

    def list_by_document(self, document_id: uuid.UUID) -> list[Passage]:
        stmt = (
            select(Passage)
            .where(Passage.document_id == document_id)
            .order_by(Passage.chunk_index.asc())
        )
        return list(self._session.scalars(stmt).all())

    def list_by_document_with_provenance(self, document_id: uuid.UUID) -> list[Passage]:
        """Return ordered passages for a single document with document and physical page spans."""
        stmt = (
            select(Passage)
            .where(Passage.document_id == document_id)
            .options(
                joinedload(Passage.document),
                selectinload(Passage.page_spans).joinedload(PassagePageSpan.document_page),
            )
            .order_by(Passage.chunk_index.asc())
        )
        return list(self._session.scalars(stmt).unique().all())

    def list_all_ordered(self) -> list[Passage]:
        """Return all passages ordered by immutable passage ID."""
        stmt = select(Passage).order_by(Passage.id.asc())
        return list(self._session.scalars(stmt).all())

    def resolve_filtered_passage_ids(
        self,
        filters: SearchFilters | None,
    ) -> set[int] | None:
        """Resolve eligible passage IDs via PostgreSQL JOIN before ranking.

        Returns None when no filters are active (preserving unfiltered retrieval).
        Returns an empty set when active filters match zero passages.
        """
        if filters is None or filters.is_empty():
            return None

        stmt = select(Passage.id).join(Document, Passage.document_id == Document.id)

        if filters.courts is not None:
            stmt = stmt.where(
                Document.court_name.is_not(None),
                Document.court_name.in_(filters.courts),
            )

        if filters.years is not None:
            stmt = stmt.where(
                Document.year.is_not(None),
                Document.year.in_(filters.years),
            )

        if filters.benches is not None:
            bench_expr = func.coalesce(Document.bench_label, Document.aws_bench)
            stmt = stmt.where(
                bench_expr.is_not(None),
                bench_expr.in_(filters.benches),
            )

        if filters.document_types is not None:
            stmt = stmt.where(Document.document_type.in_(filters.document_types))

        if filters.commercial_statuses is not None:
            stmt = stmt.where(Document.commercial_status.in_(filters.commercial_statuses))

        if filters.filename_contains is not None:
            escaped = _escape_like_pattern(filters.filename_contains)
            stmt = stmt.where(
                Document.original_filename.ilike(f"%{escaped}%", escape="\\")
            )

        return {int(pid) for pid in self._session.scalars(stmt).all()}

    def compute_corpus_checksum(self) -> tuple[str, int]:
        """Compute deterministic SHA-256 checksum over (passage.id, content_hash) pairs."""
        stmt = select(Passage.id, Passage.content_hash).order_by(Passage.id.asc())
        rows = self._session.execute(stmt).all()
        digest = hashlib.sha256()
        for passage_id, content_hash in rows:
            digest.update(f"{passage_id}:{content_hash}\n".encode("utf-8"))
        return (digest.hexdigest(), len(rows))

    def get_by_ids_with_provenance(self, passage_ids: list[int]) -> dict[int, Passage]:
        """Fetch passages with document and physical page provenance keyed by passage.id."""
        if not passage_ids:
            return {}
        stmt = (
            select(Passage)
            .where(Passage.id.in_(passage_ids))
            .options(
                joinedload(Passage.document),
                selectinload(Passage.page_spans).joinedload(PassagePageSpan.document_page),
            )
        )
        rows = list(self._session.scalars(stmt).unique().all())
        return {row.id: row for row in rows}

    def delete_by_document(self, document_id: uuid.UUID) -> None:
        """Delete passages for a document (cascades to passage_page_spans)."""
        stmt = delete(Passage).where(Passage.document_id == document_id)
        self._session.execute(stmt)
        self._session.flush()

    def create_passage_with_spans(
        self,
        *,
        document_id: uuid.UUID,
        content: str,
        content_hash: str,
        chunk_index: int,
        start_char: int,
        end_char: int,
        spans: list[dict[str, object]],
    ) -> Passage:
        """Insert a passage and its associated passage_page_spans."""
        passage = Passage(
            document_id=document_id,
            content=content,
            content_hash=content_hash,
            chunk_index=chunk_index,
            start_char=start_char,
            end_char=end_char,
        )
        self._session.add(passage)
        self._session.flush()

        for span in spans:
            span_row = PassagePageSpan(
                passage_id=passage.id,
                document_page_id=span["document_page_id"],  # type: ignore[arg-type]
                passage_start_char=int(span["passage_start_char"]),  # type: ignore[arg-type]
                passage_end_char=int(span["passage_end_char"]),  # type: ignore[arg-type]
                page_start_char=int(span["page_start_char"]),  # type: ignore[arg-type]
                page_end_char=int(span["page_end_char"]),  # type: ignore[arg-type]
            )
            self._session.add(span_row)

        self._session.flush()
        return passage
