"""ORM model for document_pages."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, Enum, ForeignKey, Index, Integer, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin
from app.db.models.enums import PageExtractionStatus

if TYPE_CHECKING:
    from app.db.models.document import Document
    from app.db.models.passage_page_span import PassagePageSpan


def _enum_values(enum_cls: type) -> list[str]:
    return [member.value for member in enum_cls]


class DocumentPage(TimestampMixin, Base):
    """Stores raw and normalized text for each physical 1-based PDF page."""

    __tablename__ = "document_pages"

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
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    clean_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    page_char_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    extraction_status: Mapped[PageExtractionStatus] = mapped_column(
        Enum(
            PageExtractionStatus,
            name="page_extraction_status_enum",
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            length=16,
        ),
        nullable=False,
        default=PageExtractionStatus.SUCCESS,
        server_default=PageExtractionStatus.SUCCESS.value,
    )

    document: Mapped[Document] = relationship(
        "Document",
        back_populates="pages",
        foreign_keys=[document_id],
    )
    passage_spans: Mapped[list[PassagePageSpan]] = relationship(
        "PassagePageSpan",
        back_populates="document_page",
        foreign_keys="PassagePageSpan.document_page_id",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        UniqueConstraint("document_id", "page_number", name="uq_document_pages_document_page_number"),
        CheckConstraint("page_number >= 1", name="page_number_positive"),
        CheckConstraint("page_char_count >= 0", name="page_char_count_non_negative"),
        Index("ix_document_pages_document_id", "document_id"),
        Index("ix_document_pages_page_number", "page_number"),
    )
