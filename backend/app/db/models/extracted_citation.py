"""ORM model for individual extracted case citations with provenance."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import (
    BigInteger,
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
from app.db.models.enums import CitationResolutionStatus

if TYPE_CHECKING:
    from app.db.models.citation_edge import CitationEdge
    from app.db.models.citation_treatment import CitationTreatment
    from app.db.models.document import Document
    from app.db.models.passage import Passage


def _enum_values(enum_cls: type) -> list[str]:
    return [member.value for member in enum_cls]


class ExtractedCitation(TimestampMixin, Base):
    """Extracted case-law reference occurrence preserving provenance and resolution state."""

    __tablename__ = "extracted_citations"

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
    target_document_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="SET NULL"),
        nullable=True,
    )
    graph_edge_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("citation_edges.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_passage_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("passages.id", ondelete="SET NULL"),
        nullable=True,
    )
    original_citation_text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_citation: Mapped[str] = mapped_column(String(512), nullable=False)
    citation_type: Mapped[str] = mapped_column(String(64), nullable=False)
    cited_case_title: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_page_numbers: Mapped[list[int]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    context_excerpt: Mapped[str] = mapped_column(Text, nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    occurrence_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    resolution_status: Mapped[CitationResolutionStatus] = mapped_column(
        Enum(
            CitationResolutionStatus,
            name="citation_resolution_status_enum",
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            length=16,
        ),
        nullable=False,
        default=CitationResolutionStatus.UNRESOLVED,
        server_default=CitationResolutionStatus.UNRESOLVED.value,
    )
    resolution_method: Mapped[str | None] = mapped_column(String(64), nullable=True)
    extraction_method: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default="deterministic_parser_v1",
    )
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    source_document: Mapped[Document] = relationship(
        "Document",
        foreign_keys=[source_document_id],
    )
    target_document: Mapped[Document | None] = relationship(
        "Document",
        foreign_keys=[target_document_id],
    )
    graph_edge: Mapped[CitationEdge | None] = relationship(
        "CitationEdge",
        back_populates="occurrences",
        foreign_keys=[graph_edge_id],
    )
    source_passage: Mapped[Passage | None] = relationship(
        "Passage",
        foreign_keys=[source_passage_id],
    )
    treatment: Mapped[CitationTreatment | None] = relationship(
        "CitationTreatment",
        back_populates="extracted_citation",
        foreign_keys="CitationTreatment.extracted_citation_id",
        uselist=False,
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        UniqueConstraint(
            "source_document_id",
            "occurrence_hash",
            name="uq_extracted_citations_doc_occurrence",
        ),
        Index("ix_extracted_citations_source_document_id", "source_document_id"),
        Index("ix_extracted_citations_target_document_id", "target_document_id"),
        Index("ix_extracted_citations_graph_edge_id", "graph_edge_id"),
        Index("ix_extracted_citations_source_passage_id", "source_passage_id"),
        Index("ix_extracted_citations_normalized_citation", "normalized_citation"),
        Index("ix_extracted_citations_resolution_status", "resolution_status"),
        Index("ix_extracted_citations_citation_type", "citation_type"),
    )
