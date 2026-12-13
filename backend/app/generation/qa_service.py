"""Grounded legal QA orchestrator combining retrieval, Groq generation, verification, and audit logging."""

import inspect
import time
import uuid
from collections import Counter
from collections.abc import Callable
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.repositories import PassageRepository, QARepository
from app.generation.citation_verifier import validate_and_ground_answer
from app.generation.exceptions import GenerationError, GroqConfigError
from app.generation.groq_client import GroqAnswerClient, create_groq_client
from app.generation.prompt_builder import build_qa_messages, estimate_messages_tokens
from app.generation.schemas import EvidencePassage, GroundedQAResult
from app.retrieval.embeddings.base import EmbeddingConfigError, EmbeddingError
from app.retrieval.evidence_classifier import (
    EvidenceRelevanceLabel,
    classify_passage_evidence,
)
from app.retrieval.exceptions import IndexMissingError, IndexStaleError
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.issue_analyzer import LegalIssueProfile, analyze_legal_issue
from app.retrieval.schemas import RetrievalMode, RetrievalResponseData, SearchFilters


class QAService:
    """Executes retrieval -> Groq grounded generation -> deterministic citation verification -> audit log."""

    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: sessionmaker[Session],
        retriever: HybridRetriever,
        groq_client_factory: Callable[[Settings], GroqAnswerClient] = create_groq_client,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._retriever = retriever
        self._groq_client_factory = groq_client_factory

    def answer_question(
        self,
        *,
        question: str,
        retrieval_mode: RetrievalMode = "hybrid",
        top_k: int = 3,
        allow_bm25_fallback: bool = False,
        session_id: uuid.UUID | None = None,
        filters: SearchFilters | None = None,
        issue_aware: bool = True,
    ) -> GroundedQAResult:
        """Answer a legal research question grounded strictly in retrieved passages."""
        started = time.perf_counter()
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be blank.")

        active_filters = filters if (filters is not None and not filters.is_empty()) else None
        issue_profile = analyze_legal_issue(cleaned_question) if issue_aware else None
        model_name = self._settings.resolved_groq_model
        actual_mode: RetrievalMode = retrieval_mode
        fallback_used = False
        retrieval_notice: str | None = None

        # Validate Groq configuration up front so missing key errors fail cleanly
        groq_client = self._groq_client_factory(self._settings)
        model_name = groq_client.model_name

        # 1. Retrieve passages via existing HybridRetriever (forwarding issue_aware when supported)
        try:
            retrieval_data = self._call_retriever_search(
                query=cleaned_question,
                mode=retrieval_mode,
                top_k=top_k,
                filters=active_filters,
                issue_aware=issue_aware,
            )
        except (IndexMissingError, IndexStaleError, EmbeddingConfigError) as exc:
            if retrieval_mode == "hybrid" and allow_bm25_fallback:
                retrieval_data = self._call_retriever_search(
                    query=cleaned_question,
                    mode="bm25",
                    top_k=top_k,
                    filters=active_filters,
                    issue_aware=issue_aware,
                )
                actual_mode = "bm25"
                fallback_used = True
                retrieval_notice = (
                    f"Hybrid retrieval unavailable ({exc}); explicitly fell back to BM25-only retrieval."
                )
            else:
                self._log_error_turn(
                    session_id=session_id,
                    question=cleaned_question,
                    requested_mode=retrieval_mode,
                    actual_mode=retrieval_mode,
                    retrieved_passage_ids=[],
                    model_name=model_name,
                    generation_status="retrieval_error",
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    error_detail=str(exc),
                )
                raise
        except EmbeddingError as exc:
            self._log_error_turn(
                session_id=session_id,
                question=cleaned_question,
                requested_mode=retrieval_mode,
                actual_mode=retrieval_mode,
                retrieved_passage_ids=[],
                model_name=model_name,
                generation_status="retrieval_error",
                latency_ms=int((time.perf_counter() - started) * 1000),
                error_detail=str(exc),
            )
            raise

        effective_issue_profile = (
            getattr(retrieval_data, "issue_profile", None) or issue_profile
        )
        evidence = self._to_evidence_passages(
            retrieval_data,
            issue_profile=effective_issue_profile,
        )
        retrieved_passage_ids = [item.passage_id for item in evidence]

        # 2. If retrieval yielded no passages, abstain immediately
        if not evidence:
            limitations = [
                "No matching passages were retrieved from the current corpus for this query."
            ]
            if active_filters is not None:
                limitations.append("Active legal metadata filters restricted the eligible corpus.")
            if retrieval_notice:
                limitations.append(retrieval_notice)
            latency_ms = int((time.perf_counter() - started) * 1000)
            qa_session_id, turn_id = self._persist_turn(
                session_id=session_id,
                question=cleaned_question,
                requested_mode=retrieval_mode,
                actual_mode=actual_mode,
                retrieved_passage_ids=[],
                model_name=model_name,
                generation_status="abstained",
                validated_citation_ids=[],
                abstained=True,
                confidence="low",
                latency_ms=latency_ms,
                citations=[],
            )
            return GroundedQAResult(
                session_id=qa_session_id,
                turn_id=turn_id,
                question=cleaned_question,
                answer=(
                    "Insufficient evidence: no relevant passages were retrieved from the ingested "
                    "corpus to answer this question."
                ),
                key_points=[],
                reasoning_summary="",
                citations=[],
                limitations=limitations,
                confidence="low",
                abstained=True,
                retrieval_mode=actual_mode,
                fallback_used=fallback_used,
                retrieval_notice=retrieval_notice,
                model_name=model_name,
                passages_supplied=0,
                latency_ms=latency_ms,
                filters=active_filters,
                issue_profile=effective_issue_profile.to_dict() if effective_issue_profile else None,
                evidence_summary={},
            )

        # 3. Fit retrieved passages within Groq TPM budget without truncating individual passages
        request_budget = self._settings.resolved_groq_request_budget
        completion_reserve = getattr(groq_client, "max_tokens", self._settings.resolved_groq_max_tokens)
        fitted_evidence, messages, budget_notice = self._fit_evidence_to_budget(
            question=cleaned_question,
            evidence=evidence,
            completion_reserve=completion_reserve,
            request_budget=request_budget,
            issue_profile=effective_issue_profile,
        )
        retrieved_passage_ids = [item.passage_id for item in fitted_evidence]
        evidence_summary = dict(
            Counter(item.evidence_role for item in fitted_evidence if item.evidence_role)
        )
        direct_count = evidence_summary.get(EvidenceRelevanceLabel.DIRECTLY_RELEVANT.value, 0)

        try:
            raw_answer = groq_client.generate_answer(messages)
        except GenerationError as exc:
            self._log_error_turn(
                session_id=session_id,
                question=cleaned_question,
                requested_mode=retrieval_mode,
                actual_mode=actual_mode,
                retrieved_passage_ids=retrieved_passage_ids,
                model_name=model_name,
                generation_status="llm_error",
                latency_ms=int((time.perf_counter() - started) * 1000),
                error_detail=str(exc),
            )
            raise

        # 4. Deterministic citation verification against PostgreSQL passages
        evidence_by_id = {item.evidence_id: item for item in fitted_evidence}
        with self._session_factory() as session:
            db_passages_by_id = PassageRepository(session).get_by_ids_with_provenance(
                retrieved_passage_ids
            )
            validated = validate_and_ground_answer(
                raw_answer=raw_answer,
                evidence_by_id=evidence_by_id,
                db_passages_by_id=db_passages_by_id,
            )

        limitations = list(validated.limitations)
        if budget_notice:
            limitations.append(budget_notice)
        if retrieval_notice:
            limitations.append(retrieval_notice)

        final_abstained = validated.abstained
        final_confidence = validated.confidence
        final_answer = validated.answer
        if effective_issue_profile is not None and direct_count == 0:
            gap_msg = (
                "No directly relevant judicial holding was identified in the supplied corpus passages "
                "for this specific legal test; supplied excerpts cover only statutory context, party submissions, "
                "or distinct legal issues."
            )
            if gap_msg not in limitations:
                limitations.append(gap_msg)
            if effective_issue_profile.legal_category == "jurisdiction_arbitrability":
                final_abstained = True
                final_confidence = "low"
                if not validated.abstained and "insufficient" not in final_answer.lower():
                    final_answer = (
                        "Insufficient direct judicial authority in the ingested corpus to establish this "
                        f"pre-reference legal test. Any grounded statutory or contextual note below does not "
                        f"resolve the main issue.\n\n{final_answer}"
                    )

        generation_status = "abstained" if final_abstained else "success"
        if validated.rejected_reasons and final_abstained and not raw_answer.abstained:
            generation_status = "validation_abstained"

        latency_ms = int((time.perf_counter() - started) * 1000)
        validated_citation_ids = [c.citation_id for c in validated.citations]
        rejection_note = "; ".join(validated.rejected_reasons) if validated.rejected_reasons else None

        qa_session_id, turn_id = self._persist_turn(
            session_id=session_id,
            question=cleaned_question,
            requested_mode=retrieval_mode,
            actual_mode=actual_mode,
            retrieved_passage_ids=retrieved_passage_ids,
            model_name=model_name,
            generation_status=generation_status,
            validated_citation_ids=validated_citation_ids,
            abstained=final_abstained,
            confidence=final_confidence,
            latency_ms=latency_ms,
            error_detail=rejection_note,
            citations=[
                {
                    "citation_id": c.citation_id,
                    "passage_id": c.passage_id,
                    "document_id": c.document_id,
                    "physical_page_numbers": c.physical_page_numbers,
                    "supporting_excerpt": c.supporting_excerpt,
                }
                for c in validated.citations
            ],
        )

        return GroundedQAResult(
            session_id=qa_session_id,
            turn_id=turn_id,
            question=cleaned_question,
            answer=final_answer,
            key_points=validated.key_points,
            reasoning_summary=validated.reasoning_summary,
            citations=validated.citations,
            limitations=limitations,
            confidence=final_confidence,
            abstained=final_abstained,
            retrieval_mode=actual_mode,
            fallback_used=fallback_used,
            retrieval_notice=retrieval_notice,
            model_name=model_name,
            passages_supplied=len(fitted_evidence),
            latency_ms=latency_ms,
            filters=active_filters,
            issue_profile=effective_issue_profile.to_dict() if effective_issue_profile else None,
            evidence_summary=evidence_summary if effective_issue_profile else None,
        )

    def _call_retriever_search(
        self,
        *,
        query: str,
        mode: RetrievalMode,
        top_k: int,
        filters: SearchFilters | None,
        issue_aware: bool,
    ) -> RetrievalResponseData:
        kwargs: dict[str, Any] = {
            "query": query,
            "mode": mode,
            "top_k": top_k,
            "filters": filters,
        }
        if issue_aware:
            try:
                sig = inspect.signature(self._retriever.search)
                if "issue_aware" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    kwargs["issue_aware"] = True
            except (TypeError, ValueError):
                pass
        return self._retriever.search(**kwargs)

    @staticmethod
    def _fit_evidence_to_budget(
        *,
        question: str,
        evidence: list[EvidencePassage],
        completion_reserve: int,
        request_budget: int,
        issue_profile: LegalIssueProfile | None = None,
    ) -> tuple[list[EvidencePassage], list[dict[str, str]], str | None]:
        """Drop lowest-ranked trailing passages if needed to fit within Groq TPM budget."""
        selected = list(evidence)
        while selected:
            messages = build_qa_messages(question, selected, issue_profile=issue_profile)
            estimated_total = estimate_messages_tokens(messages) + completion_reserve
            if estimated_total <= request_budget:
                notice = None
                if len(selected) < len(evidence):
                    notice = (
                        f"Supplied {len(selected)} of {len(evidence)} retrieved passages to stay "
                        f"within the configured {request_budget}-token Groq request budget."
                    )
                return (selected, messages, notice)
            selected.pop()

        raise GroqConfigError(
            f"Question and minimum evidence exceed the configured {request_budget}-token budget."
        )

    @staticmethod
    def _to_evidence_passages(
        retrieval_data: RetrievalResponseData,
        *,
        issue_profile: LegalIssueProfile | None = None,
    ) -> list[EvidencePassage]:
        seen_ids: set[int] = set()
        evidence: list[EvidencePassage] = []
        for item in retrieval_data.results:
            if item.passage_id in seen_ids:
                continue
            seen_ids.add(item.passage_id)
            idx = len(evidence) + 1
            ev_cls = getattr(item, "evidence_classification", None)
            if ev_cls is None and issue_profile is not None:
                ev_cls = classify_passage_evidence(
                    passage_id=item.passage_id,
                    document_id=item.document_id,
                    physical_page_numbers=item.physical_page_numbers,
                    passage_text=item.passage_text,
                    issue_profile=issue_profile,
                )
            ev_fn = getattr(ev_cls, "evidence_function", None) if ev_cls else None
            evidence.append(
                EvidencePassage(
                    evidence_id=f"E{idx}",
                    passage_id=item.passage_id,
                    document_id=item.document_id,
                    original_filename=item.original_filename,
                    local_filename=item.local_filename,
                    court=item.court,
                    year=item.year,
                    bench=item.bench,
                    document_type=item.document_type,
                    commercial_status=item.commercial_status,
                    physical_page_numbers=item.physical_page_numbers,
                    passage_text=item.passage_text,
                    evidence_role=ev_cls.classification.value if ev_cls else None,
                    evidence_function=ev_fn.value if hasattr(ev_fn, "value") else (str(ev_fn) if ev_fn else None),
                    statement_type=ev_cls.statement_type if ev_cls else None,
                    role_justification=ev_cls.justification if ev_cls else None,
                )
            )
        return evidence

    def _persist_turn(
        self,
        *,
        session_id: uuid.UUID | None,
        question: str,
        requested_mode: str,
        actual_mode: str,
        retrieved_passage_ids: list[int],
        model_name: str,
        generation_status: str,
        validated_citation_ids: list[str],
        abstained: bool,
        confidence: str,
        latency_ms: int,
        citations: list[dict[str, object]],
        error_detail: str | None = None,
    ) -> tuple[uuid.UUID, uuid.UUID]:
        with self._session_factory() as session:
            qa_repo = QARepository(session)
            qa_session = qa_repo.get_or_create_session(
                session_id=session_id,
                title=question[:120],
            )
            turn = qa_repo.record_turn(
                session_id=qa_session.id,
                question=question,
                requested_retrieval_mode=requested_mode,
                actual_retrieval_mode=actual_mode,
                retrieved_passage_ids=retrieved_passage_ids,
                model_name=model_name,
                generation_status=generation_status,
                validated_citation_ids=validated_citation_ids,
                abstained=abstained,
                confidence=confidence,
                latency_ms=latency_ms,
                error_detail=error_detail,
                citations=citations,
            )
            session.commit()
            return (qa_session.id, turn.id)

    def _log_error_turn(
        self,
        *,
        session_id: uuid.UUID | None,
        question: str,
        requested_mode: str,
        actual_mode: str,
        retrieved_passage_ids: list[int],
        model_name: str,
        generation_status: str,
        latency_ms: int,
        error_detail: str,
    ) -> None:
        try:
            self._persist_turn(
                session_id=session_id,
                question=question,
                requested_mode=requested_mode,
                actual_mode=actual_mode,
                retrieved_passage_ids=retrieved_passage_ids,
                model_name=model_name,
                generation_status=generation_status,
                validated_citation_ids=[],
                abstained=True,
                confidence="low",
                latency_ms=latency_ms,
                citations=[],
                error_detail=error_detail,
            )
        except Exception:
            # Never mask the primary domain error if audit logging fails
            pass
