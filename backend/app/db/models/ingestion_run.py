"""ORM model for ingestion_runs."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import DateTime, Enum, Index, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin
from app.db.models.enums import IngestionRunStatus, IngestionRunType

if TYPE_CHECKING:
    from app.db.models.document import Document
    from app.db.models.document_metadata import DocumentMetadata


def _enum_values(enum_cls: type) -> list[str]:
    return [member.value for member in enum_cls]


class IngestionRun(TimestampMixin, Base):
    """Tracks each document ingestion execution and its aggregate counts."""

    __tablename__ = "ingestion_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    run_type: Mapped[IngestionRunType] = mapped_column(
        Enum(
            IngestionRunType,
            name="ingestion_run_type_enum",
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=IngestionRunType.INCREMENTAL,
        server_default=IngestionRunType.INCREMENTAL.value,
    )
    source_manifest: Mapped[str | None] = mapped_column(Text, nullable=True)
    parser_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    chunker_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[IngestionRunStatus] = mapped_column(
        Enum(
            IngestionRunStatus,
            name="ingestion_run_status_enum",
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=IngestionRunStatus.RUNNING,
        server_default=IngestionRunStatus.RUNNING.value,
    )
    docs_discovered: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    docs_processed: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    docs_skipped: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    docs_failed: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    error_summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    documents: Mapped[list[Document]] = relationship(
        "Document",
        back_populates="latest_ingestion_run",
        foreign_keys="Document.latest_ingestion_run_id",
    )
    metadata_versions: Mapped[list[DocumentMetadata]] = relationship(
        "DocumentMetadata",
        back_populates="ingestion_run",
        foreign_keys="DocumentMetadata.ingestion_run_id",
    )

    __table_args__ = (
        Index("ix_ingestion_runs_status", "status"),
        Index("ix_ingestion_runs_started_at", "started_at"),
    )
