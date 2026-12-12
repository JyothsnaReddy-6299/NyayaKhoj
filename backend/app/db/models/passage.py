"""ORM model for passages."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, CheckConstraint, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.db.models.document import Document
    from app.db.models.passage_embedding import PassageEmbedding
    from app.db.models.passage_page_span import PassagePageSpan


class Passage(TimestampMixin, Base):
    """Searchable chunked text unit with immutable integer primary key."""

    __tablename__ = "passages"

    id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)

    document: Mapped[Document] = relationship(
        "Document",
        back_populates="passages",
        foreign_keys=[document_id],
    )
    page_spans: Mapped[list[PassagePageSpan]] = relationship(
        "PassagePageSpan",
        back_populates="passage",
        foreign_keys="PassagePageSpan.passage_id",
        cascade="all, delete-orphan",
        order_by="PassagePageSpan.passage_start_char.asc()",
    )
    embeddings: Mapped[list[PassageEmbedding]] = relationship(
        "PassageEmbedding",
        back_populates="passage",
        foreign_keys="PassageEmbedding.passage_id",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_passages_document_chunk_index"),
        CheckConstraint("chunk_index >= 0", name="chunk_index_non_negative"),
        CheckConstraint("start_char >= 0 AND end_char >= start_char", name="valid_char_range"),
        Index("ix_passages_document_id", "document_id"),
        Index("ix_passages_content_hash", "content_hash"),
    )
