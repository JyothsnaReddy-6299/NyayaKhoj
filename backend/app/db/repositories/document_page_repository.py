"""Repository for document_pages persistence."""

import uuid

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.models.document_page import DocumentPage
from app.db.models.enums import PageExtractionStatus
from app.db.repositories.base import BaseRepository


class DocumentPageRepository(BaseRepository[DocumentPage]):
    """Encapsulates all SQL queries for document_pages."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, DocumentPage)

    def list_by_document(self, document_id: uuid.UUID) -> list[DocumentPage]:
        stmt = (
            select(DocumentPage)
            .where(DocumentPage.document_id == document_id)
            .order_by(DocumentPage.page_number.asc())
        )
        return list(self._session.scalars(stmt).all())

    def delete_by_document(self, document_id: uuid.UUID) -> None:
        stmt = delete(DocumentPage).where(DocumentPage.document_id == document_id)
        self._session.execute(stmt)
        self._session.flush()

    def bulk_create_pages(
        self,
        document_id: uuid.UUID,
        pages: list[dict[str, object]],
    ) -> list[DocumentPage]:
        """Insert extracted physical pages for a document."""
        rows: list[DocumentPage] = []
        for item in pages:
            row = DocumentPage(
                document_id=document_id,
                page_number=int(item["page_number"]),  # type: ignore[arg-type]
                raw_text=str(item["raw_text"]),
                clean_text=str(item["clean_text"]),
                page_char_count=int(item["page_char_count"]),  # type: ignore[arg-type]
                extraction_status=PageExtractionStatus(item["extraction_status"]),
            )
            self._session.add(row)
            rows.append(row)
        self._session.flush()
        return rows
