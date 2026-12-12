"""ORM model for versioned document_metadata with field provenance."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    Boolean,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin
from app.db.models.enums import ExtractionMethod

if TYPE_CHECKING:
    from app.db.models.document import Document
    from app.db.models.ingestion_run import IngestionRun


def _enum_values(enum_cls: type) -> list[str]:
    return [member.value for member in enum_cls]


class DocumentMetadata(TimestampMixin, Base):
    """Versioned structured legal metadata and field-level provenance for a document."""

    __tablename__ = "document_metadata"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    is_current: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )
    ingestion_run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("ingestion_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    extraction_method: Mapped[ExtractionMethod] = mapped_column(
        Enum(
            ExtractionMethod,
            name="extraction_method_enum",
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
    )
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Maps individual metadata fields to source details (e.g. parquet column, regex rule, page #)
    field_provenance_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    # Structured legal fields
    judges: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    petitioners: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    respondents: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    advocates: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    statutes_cited: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    sections_cited: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    case_citations_mentioned: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    legal_issues: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    dispute_category: Mapped[str | None] = mapped_column(String(255), nullable=True)
    outcome_summary: Mapped[str | None] = mapped_column(Text, nullable=True)

    document: Mapped[Document] = relationship(
        "Document",
        back_populates="metadata_versions",
        foreign_keys=[document_id],
    )
    ingestion_run: Mapped[IngestionRun | None] = relationship(
        "IngestionRun",
        back_populates="metadata_versions",
        foreign_keys=[ingestion_run_id],
    )

    __table_args__ = (
        UniqueConstraint("document_id", "version", name="uq_document_metadata_document_version"),
        Index(
            "uq_document_metadata_one_current_per_doc",
            "document_id",
            unique=True,
            postgresql_where=text("is_current = true"),
        ),
        Index("ix_document_metadata_document_id", "document_id"),
        Index("ix_document_metadata_ingestion_run_id", "ingestion_run_id"),
        Index("ix_document_metadata_extraction_method", "extraction_method"),
    )
