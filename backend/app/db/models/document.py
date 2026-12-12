"""ORM model for documents."""

from __future__ import annotations

import uuid
from datetime import date
from typing import TYPE_CHECKING

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin
from app.db.models.enums import CommercialStatus, DocumentType, ProcessingStatus

if TYPE_CHECKING:
    from app.db.models.document_metadata import DocumentMetadata
    from app.db.models.document_page import DocumentPage
    from app.db.models.ingestion_run import IngestionRun
    from app.db.models.passage import Passage


def _enum_values(enum_cls: type) -> list[str]:
    return [member.value for member in enum_cls]


class Document(TimestampMixin, Base):
    """Canonical registry entry for each source PDF document."""

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    cnr: Mapped[str | None] = mapped_column(String(64), nullable=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    local_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    relative_path: Mapped[str] = mapped_column(Text, nullable=False)
    s3_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Court & case identifiers
    court_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    aws_court_code: Mapped[str | None] = mapped_column(String(32), nullable=True)
    aws_bench: Mapped[str | None] = mapped_column(String(64), nullable=True)
    bench_label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    case_title: Mapped[str | None] = mapped_column(Text, nullable=True)
    case_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    case_number: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # Separate date fields to preserve provenance without silent overwriting
    parquet_decision_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    filename_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    extracted_order_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    disposal_nature: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # Conservative classification & orthogonal verification flags
    document_type: Mapped[DocumentType] = mapped_column(
        Enum(
            DocumentType,
            name="document_type_enum",
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=DocumentType.UNKNOWN,
        server_default=DocumentType.UNKNOWN.value,
    )
    document_type_basis: Mapped[str | None] = mapped_column(Text, nullable=True)
    commercial_status: Mapped[CommercialStatus] = mapped_column(
        Enum(
            CommercialStatus,
            name="commercial_status_enum",
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=CommercialStatus.UNVERIFIED,
        server_default=CommercialStatus.UNVERIFIED.value,
    )
    is_human_reviewed: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )

    processing_status: Mapped[ProcessingStatus] = mapped_column(
        Enum(
            ProcessingStatus,
            name="processing_status_enum",
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=ProcessingStatus.PENDING,
        server_default=ProcessingStatus.PENDING.value,
    )
    needs_ocr: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    processing_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    latest_ingestion_run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("ingestion_runs.id", ondelete="SET NULL"),
        nullable=True,
    )

    latest_ingestion_run: Mapped[IngestionRun | None] = relationship(
        "IngestionRun",
        back_populates="documents",
        foreign_keys=[latest_ingestion_run_id],
    )
    metadata_versions: Mapped[list[DocumentMetadata]] = relationship(
        "DocumentMetadata",
        back_populates="document",
        foreign_keys="DocumentMetadata.document_id",
        cascade="all, delete-orphan",
        order_by="DocumentMetadata.version.desc()",
    )
    pages: Mapped[list[DocumentPage]] = relationship(
        "DocumentPage",
        back_populates="document",
        foreign_keys="DocumentPage.document_id",
        cascade="all, delete-orphan",
        order_by="DocumentPage.page_number.asc()",
    )
    passages: Mapped[list[Passage]] = relationship(
        "Passage",
        back_populates="document",
        foreign_keys="Passage.document_id",
        cascade="all, delete-orphan",
        order_by="Passage.chunk_index.asc()",
    )

    __table_args__ = (
        Index("uq_documents_sha256_hash", "sha256_hash", unique=True),
        Index("uq_documents_relative_path", "relative_path", unique=True),
        Index("ix_documents_cnr", "cnr"),
        Index("ix_documents_bench_year", "aws_bench", "year"),
        Index("ix_documents_doc_type_comm_status", "document_type", "commercial_status"),
        Index("ix_documents_processing_status", "processing_status"),
        Index("ix_documents_latest_ingestion_run_id", "latest_ingestion_run_id"),
    )
