"""ORM model for passage_embeddings."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.db.models.passage import Passage


class PassageEmbedding(Base):
    """Stores compact float32 embedding vectors per passage content hash and config."""

    __tablename__ = "passage_embeddings"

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
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    passage: Mapped[Passage] = relationship(
        "Passage",
        back_populates="embeddings",
        foreign_keys=[passage_id],
    )

    __table_args__ = (
        UniqueConstraint(
            "passage_id",
            "content_hash",
            "provider",
            "model",
            "dimensions",
            name="uq_passage_embeddings_passage_cfg",
        ),
        CheckConstraint("dimensions > 0", name="dimensions_positive"),
        Index("ix_passage_embeddings_passage_id", "passage_id"),
        Index("ix_passage_embeddings_cfg", "provider", "model", "dimensions"),
    )
