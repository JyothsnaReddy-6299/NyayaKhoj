"""ORM models for QA sessions, turns, and verified citations."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.db.models.qa_turn import QATurn


class QASession(TimestampMixin, Base):
    """Groups one or more grounded legal QA interactions."""

    __tablename__ = "qa_sessions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)

    turns: Mapped[list[QATurn]] = relationship(
        "QATurn",
        back_populates="session",
        foreign_keys="QATurn.session_id",
        cascade="all, delete-orphan",
        order_by="QATurn.created_at.asc()",
    )
