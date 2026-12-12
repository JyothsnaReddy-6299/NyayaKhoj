"""ORM model for qa_turns."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, String, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.db.models.qa_citation import QACitation
    from app.db.models.qa_session import QASession


class QATurn(Base):
    """Audit record for a single QA request, retrieval provenance, and generation outcome."""

    __tablename__ = "qa_turns"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("qa_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    requested_retrieval_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    actual_retrieval_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    retrieved_passage_ids: Mapped[list[int]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    generation_status: Mapped[str] = mapped_column(String(32), nullable=False)
    validated_citation_ids: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    abstained: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    confidence: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="low",
        server_default="low",
    )
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    session: Mapped[QASession] = relationship(
        "QASession",
        back_populates="turns",
        foreign_keys=[session_id],
    )
    citations: Mapped[list[QACitation]] = relationship(
        "QACitation",
        back_populates="turn",
        foreign_keys="QACitation.qa_turn_id",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index("ix_qa_turns_session_id", "session_id"),
        Index("ix_qa_turns_generation_status", "generation_status"),
        Index("ix_qa_turns_created_at", "created_at"),
    )
