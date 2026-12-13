"""ORM model for deduplicated corpus document-to-document citation edges."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.db.models.citation_treatment import CitationTreatment
    from app.db.models.document import Document
    from app.db.models.extracted_citation import ExtractedCitation


class CitationEdge(TimestampMixin, Base):
    """Unique directed citation edge from a citing corpus document to a cited corpus document.

    Represents only that `source_document` references `target_document` (does NOT imply
    precedential weight or judicial treatment such as followed, distinguished, or overruled).
    """

    __tablename__ = "citation_edges"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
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
    mention_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    normalized_citations: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    source_page_numbers: Mapped[list[int]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    resolution_method: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    source_document: Mapped[Document] = relationship(
        "Document",
        foreign_keys=[source_document_id],
    )
    target_document: Mapped[Document] = relationship(
        "Document",
        foreign_keys=[target_document_id],
    )
    occurrences: Mapped[list[ExtractedCitation]] = relationship(
        "ExtractedCitation",
        back_populates="graph_edge",
        foreign_keys="ExtractedCitation.graph_edge_id",
    )
    treatments: Mapped[list[CitationTreatment]] = relationship(
        "CitationTreatment",
        back_populates="citation_edge",
        foreign_keys="CitationTreatment.citation_edge_id",
    )

    __table_args__ = (
        UniqueConstraint(
            "source_document_id",
            "target_document_id",
            name="uq_citation_edges_source_target",
        ),
        CheckConstraint(
            "source_document_id <> target_document_id",
            name="ck_citation_edges_no_self_citation",
        ),
        Index("ix_citation_edges_source_document_id", "source_document_id"),
        Index("ix_citation_edges_target_document_id", "target_document_id"),
    )
