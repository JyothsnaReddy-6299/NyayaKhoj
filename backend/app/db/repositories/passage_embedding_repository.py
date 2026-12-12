"""Repository for passage_embeddings persistence."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models.passage_embedding import PassageEmbedding
from app.db.repositories.base import BaseRepository


class PassageEmbeddingRepository(BaseRepository[PassageEmbedding]):
    """Encapsulates all SQL queries for passage_embeddings."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, PassageEmbedding)

    def list_for_config(
        self,
        *,
        provider: str,
        model: str,
        dimensions: int,
    ) -> list[PassageEmbedding]:
        stmt = (
            select(PassageEmbedding)
            .where(
                PassageEmbedding.provider == provider,
                PassageEmbedding.model == model,
                PassageEmbedding.dimensions == dimensions,
            )
            .order_by(PassageEmbedding.passage_id.asc())
        )
        return list(self._session.scalars(stmt).all())

    def get_existing_key_map(
        self,
        *,
        provider: str,
        model: str,
        dimensions: int,
    ) -> dict[tuple[int, str], PassageEmbedding]:
        """Return existing embeddings keyed by (passage_id, content_hash)."""
        rows = self.list_for_config(provider=provider, model=model, dimensions=dimensions)
        return {(row.passage_id, row.content_hash): row for row in rows}

    def create_embedding(
        self,
        *,
        passage_id: int,
        content_hash: str,
        provider: str,
        model: str,
        dimensions: int,
        vector_data: bytes,
    ) -> PassageEmbedding:
        row = PassageEmbedding(
            passage_id=passage_id,
            content_hash=content_hash,
            provider=provider,
            model=model,
            dimensions=dimensions,
            vector_data=vector_data,
        )
        self._session.add(row)
        self._session.flush()
        return row
