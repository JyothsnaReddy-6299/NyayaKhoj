"""ORM model for passage_page_spans."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, CheckConstraint, ForeignKey, Index, Integer, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.db.models.document_page import DocumentPage
    from app.db.models.passage import Passage


class PassagePageSpan(Base):
    """Links a passage slice to its exact physical page and page-relative character offsets."""

    __tablename__ = "passage_page_spans"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    passage_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("passages.id", ondelete="CASCADE"),
        nullable=False,
    )
    document_page_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("document_pages.id", ondelete="CASCADE"),
        nullable=False,
    )
    passage_start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    passage_end_char: Mapped[int] = mapped_column(Integer, nullable=False)
    page_start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end_char: Mapped[int] = mapped_column(Integer, nullable=False)

    passage: Mapped[Passage] = relationship(
        "Passage",
        back_populates="page_spans",
        foreign_keys=[passage_id],
    )
    document_page: Mapped[DocumentPage] = relationship(
        "DocumentPage",
        back_populates="passage_spans",
        foreign_keys=[document_page_id],
    )

    __table_args__ = (
        UniqueConstraint(
            "passage_id",
            "document_page_id",
            name="uq_passage_page_spans_passage_page",
        ),
        CheckConstraint(
            "passage_start_char >= 0 AND passage_end_char >= passage_start_char",
            name="valid_passage_char_range",
        ),
        CheckConstraint(
            "page_start_char >= 0 AND page_end_char >= page_start_char",
            name="valid_page_char_range",
        ),
        Index("ix_passage_page_spans_passage_id", "passage_id"),
        Index("ix_passage_page_spans_document_page_id", "document_page_id"),
    )
