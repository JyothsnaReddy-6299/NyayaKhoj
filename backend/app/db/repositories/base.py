"""Generic base repository using SQLAlchemy 2.x Session."""

import uuid
from typing import Generic, TypeVar

from sqlalchemy.orm import Session

from app.db.base import Base

ModelT = TypeVar("ModelT", bound=Base)


class BaseRepository(Generic[ModelT]):
    """Base repository encapsulating common session operations."""

    def __init__(self, session: Session, model: type[ModelT]) -> None:
        self._session = session
        self._model = model

    @property
    def session(self) -> Session:
        return self._session

    def get_by_id(self, entity_id: uuid.UUID) -> ModelT | None:
        return self._session.get(self._model, entity_id)

    def add(self, instance: ModelT) -> ModelT:
        self._session.add(instance)
        return instance

    def flush(self) -> None:
        self._session.flush()
