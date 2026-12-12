"""Repository for QA sessions, turns, and verified citations."""

import uuid

from sqlalchemy.orm import Session

from app.db.models.qa_citation import QACitation
from app.db.models.qa_session import QASession
from app.db.models.qa_turn import QATurn
from app.db.repositories.base import BaseRepository


class QARepository(BaseRepository[QATurn]):
    """Encapsulates all SQL persistence for QA sessions, turns, and citations."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, QATurn)

    def get_or_create_session(
        self,
        *,
        session_id: uuid.UUID | None = None,
        title: str | None = None,
    ) -> QASession:
        if session_id is not None:
            existing = self._session.get(QASession, session_id)
            if existing is not None:
                return existing

        qa_session = QASession(id=session_id or uuid.uuid4(), title=title)
        self._session.add(qa_session)
        self._session.flush()
        return qa_session

    def record_turn(
        self,
        *,
        session_id: uuid.UUID,
        question: str,
        requested_retrieval_mode: str,
        actual_retrieval_mode: str,
        retrieved_passage_ids: list[int],
        model_name: str,
        generation_status: str,
        validated_citation_ids: list[str],
        abstained: bool,
        confidence: str,
        latency_ms: int,
        error_detail: str | None = None,
        citations: list[dict[str, object]] | None = None,
    ) -> QATurn:
        turn = QATurn(
            session_id=session_id,
            question=question,
            requested_retrieval_mode=requested_retrieval_mode,
            actual_retrieval_mode=actual_retrieval_mode,
            retrieved_passage_ids=retrieved_passage_ids,
            model_name=model_name,
            generation_status=generation_status,
            validated_citation_ids=validated_citation_ids,
            abstained=abstained,
            confidence=confidence,
            latency_ms=latency_ms,
            error_detail=error_detail,
        )
        self._session.add(turn)
        self._session.flush()

        for cite in citations or []:
            row = QACitation(
                qa_turn_id=turn.id,
                citation_id=str(cite["citation_id"]),
                passage_id=int(cite["passage_id"]),  # type: ignore[arg-type]
                document_id=cite["document_id"],  # type: ignore[arg-type]
                physical_page_numbers=list(cite["physical_page_numbers"]),  # type: ignore[arg-type]
                supporting_excerpt=str(cite["supporting_excerpt"]),
            )
            self._session.add(row)

        self._session.flush()
        return turn
