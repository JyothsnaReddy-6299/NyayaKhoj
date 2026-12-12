"""Repository for ingestion_runs persistence."""

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models.enums import IngestionRunStatus, IngestionRunType
from app.db.models.ingestion_run import IngestionRun
from app.db.repositories.base import BaseRepository


class IngestionRunRepository(BaseRepository[IngestionRun]):
    """Encapsulates all SQL queries for ingestion_runs."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, IngestionRun)

    def create_run(
        self,
        *,
        run_type: IngestionRunType = IngestionRunType.INCREMENTAL,
        source_manifest: str | None = None,
        parser_version: str | None = None,
        chunker_version: str | None = None,
    ) -> IngestionRun:
        run = IngestionRun(
            run_type=run_type,
            source_manifest=source_manifest,
            parser_version=parser_version,
            chunker_version=chunker_version,
            status=IngestionRunStatus.RUNNING,
        )
        self._session.add(run)
        self._session.flush()
        return run

    def finish_run(
        self,
        run_id: uuid.UUID,
        *,
        status: IngestionRunStatus,
        docs_discovered: int,
        docs_processed: int,
        docs_skipped: int,
        docs_failed: int,
        error_summary: dict[str, Any] | None = None,
    ) -> IngestionRun | None:
        run = self.get_by_id(run_id)
        if run is None:
            return None
        run.status = status
        run.docs_discovered = docs_discovered
        run.docs_processed = docs_processed
        run.docs_skipped = docs_skipped
        run.docs_failed = docs_failed
        run.error_summary = error_summary
        run.finished_at = datetime.now(timezone.utc)
        self._session.flush()
        return run

    def list_recent(self, *, limit: int = 20) -> list[IngestionRun]:
        stmt = (
            select(IngestionRun)
            .order_by(IngestionRun.started_at.desc())
            .limit(limit)
        )
        return list(self._session.scalars(stmt).all())
