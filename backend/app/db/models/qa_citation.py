"""ORM model for qa_citations."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, String, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.db.models.document import Document
    from app.db.models.passage import Passage
    from app.db.models.qa_turn import QATurn


class QACitation(Base):
    """Verified citation linking a QA turn to an exact PostgreSQL passage and physical pages."""

    __tablename__ = "qa_citations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    qa_turn_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("qa_turns.id", ondelete="CASCADE"),
        nullable=False,
    )
    citation_id: Mapped[str] = mapped_column(String(16), nullable=False)
    passage_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("passages.id", ondelete="CASCADE"),
        nullable=False,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    physical_page_numbers: Mapped[list[int]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    supporting_excerpt: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    turn: Mapped[QATurn] = relationship(
        "QATurn",
        back_populates="citations",
        foreign_keys=[qa_turn_id],
    )
    passage: Mapped[Passage] = relationship("Passage", foreign_keys=[passage_id])
    document: Mapped[Document] = relationship("Document", foreign_keys=[document_id])

    __table_args__ = (
        Index("ix_qa_citations_qa_turn_id", "qa_turn_id"),
        Index("ix_qa_citations_passage_id", "passage_id"),
        Index("ix_qa_citations_document_id", "document_id"),
    )
