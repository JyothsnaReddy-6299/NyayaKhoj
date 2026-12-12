"""Repository for versioned document_metadata persistence."""

import uuid
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.db.models.document_metadata import DocumentMetadata
from app.db.models.enums import ExtractionMethod
from app.db.repositories.base import BaseRepository


class DocumentMetadataRepository(BaseRepository[DocumentMetadata]):
    """Encapsulates all SQL queries and versioning logic for document_metadata."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, DocumentMetadata)

    def get_current_for_document(self, document_id: uuid.UUID) -> DocumentMetadata | None:
        stmt = select(DocumentMetadata).where(
            DocumentMetadata.document_id == document_id,
            DocumentMetadata.is_current.is_(True),
        )
        return self._session.scalar(stmt)

    def list_versions_for_document(self, document_id: uuid.UUID) -> list[DocumentMetadata]:
        stmt = (
            select(DocumentMetadata)
            .where(DocumentMetadata.document_id == document_id)
            .order_by(DocumentMetadata.version.desc())
        )
        return list(self._session.scalars(stmt).all())

    def add_new_version(
        self,
        *,
        document_id: uuid.UUID,
        extraction_method: ExtractionMethod,
        ingestion_run_id: uuid.UUID | None = None,
        confidence_score: float | None = None,
        field_provenance_json: dict[str, Any] | None = None,
        judges: list[str] | None = None,
        petitioners: list[str] | None = None,
        respondents: list[str] | None = None,
        advocates: dict[str, Any] | None = None,
        statutes_cited: list[str] | None = None,
        sections_cited: list[str] | None = None,
        case_citations_mentioned: list[str] | None = None,
        legal_issues: list[str] | None = None,
        dispute_category: str | None = None,
        outcome_summary: str | None = None,
    ) -> DocumentMetadata:
        """Create a new current metadata version and retire any previous current version."""
        current_max_stmt = select(func.coalesce(func.max(DocumentMetadata.version), 0)).where(
            DocumentMetadata.document_id == document_id
        )
        next_version = int(self._session.scalar(current_max_stmt) or 0) + 1

        # Retire any existing current metadata row before inserting the new current row
        self._session.execute(
            update(DocumentMetadata)
            .where(
                DocumentMetadata.document_id == document_id,
                DocumentMetadata.is_current.is_(True),
            )
            .values(is_current=False)
        )
        self._session.flush()

        metadata_row = DocumentMetadata(
            document_id=document_id,
            version=next_version,
            is_current=True,
            ingestion_run_id=ingestion_run_id,
            extraction_method=extraction_method,
            confidence_score=confidence_score,
            field_provenance_json=field_provenance_json or {},
            judges=judges or [],
            petitioners=petitioners or [],
            respondents=respondents or [],
            advocates=advocates or {},
            statutes_cited=statutes_cited or [],
            sections_cited=sections_cited or [],
            case_citations_mentioned=case_citations_mentioned or [],
            legal_issues=legal_issues or [],
            dispute_category=dispute_category,
            outcome_summary=outcome_summary,
        )
        self._session.add(metadata_row)
        self._session.flush()
        return metadata_row
