"""ORM model for evidence-grounded judicial treatment analysis of resolved citations."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin
from app.db.models.enums import TreatmentAnalysisStatus, TreatmentType

if TYPE_CHECKING:
    from app.db.models.citation_edge import CitationEdge
    from app.db.models.document import Document
    from app.db.models.extracted_citation import ExtractedCitation
    from app.db.models.passage import Passage


def _enum_values(enum_cls: type) -> list[str]:
    return [member.value for member in enum_cls]


class CitationTreatment(TimestampMixin, Base):
    """Occurrence-level judicial treatment classification for a resolved citation.

    Relationship direction always follows the citation graph:
    `source_document` (later/citing judgment) -> `target_document` (earlier/cited judgment).
    Multiple occurrences along the same edge retain separate treatment records so
    distinct judicial contexts are never silently collapsed.
    """

    __tablename__ = "citation_treatments"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    extracted_citation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("extracted_citations.id", ondelete="CASCADE"),
        nullable=False,
    )
    citation_edge_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("citation_edges.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    target_document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_passage_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("passages.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_passage_content_hash: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )
    source_page_numbers: Mapped[list[int]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    treatment_type: Mapped[TreatmentType] = mapped_column(
        Enum(
            TreatmentType,
            name="treatment_type_enum",
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=TreatmentType.UNCLEAR,
        server_default=TreatmentType.UNCLEAR.value,
    )
    analysis_status: Mapped[TreatmentAnalysisStatus] = mapped_column(
        Enum(
            TreatmentAnalysisStatus,
            name="treatment_analysis_status_enum",
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=TreatmentAnalysisStatus.PENDING,
        server_default=TreatmentAnalysisStatus.PENDING.value,
    )
    evidence_quotation: Mapped[str | None] = mapped_column(Text, nullable=True)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    verification_passed: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    rejection_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    analyzed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    extracted_citation: Mapped[ExtractedCitation] = relationship(
        "ExtractedCitation",
        back_populates="treatment",
        foreign_keys=[extracted_citation_id],
    )
    citation_edge: Mapped[CitationEdge | None] = relationship(
        "CitationEdge",
        back_populates="treatments",
        foreign_keys=[citation_edge_id],
    )
    source_document: Mapped[Document] = relationship(
        "Document",
        foreign_keys=[source_document_id],
    )
    target_document: Mapped[Document] = relationship(
        "Document",
        foreign_keys=[target_document_id],
    )
    source_passage: Mapped[Passage | None] = relationship(
        "Passage",
        foreign_keys=[source_passage_id],
    )

    __table_args__ = (
        UniqueConstraint(
            "extracted_citation_id",
            name="uq_citation_treatments_extracted_citation",
        ),
        CheckConstraint(
            "source_document_id <> target_document_id",
            name="ck_citation_treatments_no_self_treatment",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_citation_treatments_confidence_range",
        ),
        Index("ix_citation_treatments_citation_edge_id", "citation_edge_id"),
        Index("ix_citation_treatments_source_document_id", "source_document_id"),
        Index("ix_citation_treatments_target_document_id", "target_document_id"),
        Index("ix_citation_treatments_treatment_type", "treatment_type"),
        Index("ix_citation_treatments_analysis_status", "analysis_status"),
    )
