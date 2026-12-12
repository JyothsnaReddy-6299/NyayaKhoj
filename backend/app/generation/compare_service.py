"""Document-scoped grounded comparison service for two selected judgments."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.models.document import Document
from app.db.models.document_metadata import DocumentMetadata
from app.db.models.enums import ProcessingStatus
from app.db.models.passage import Passage
from app.db.repositories import (
    DocumentMetadataRepository,
    DocumentRepository,
    PassageRepository,
)
from app.generation.citation_verifier import validate_and_ground_comparison
from app.generation.compare_prompt_builder import (
    build_compare_messages,
    estimate_compare_prompt_overhead,
    format_compare_evidence_block,
)
from app.generation.compare_schemas import (
    CaseDetailsComparisonSection,
    CompareDocumentsResponse,
    ComparisonDocumentSummary,
    CoverageMode,
    LLMCompareRawResponse,
    OverallComparisonSection,
    PointsComparisonSection,
    TextComparisonSection,
    VerifiedCaseDetailsSide,
    VerifiedPointsSide,
    VerifiedTextSide,
)
from app.generation.exceptions import GroqConfigError
from app.generation.groq_client import GroqAnswerClient, create_groq_client
from app.generation.prompt_builder import estimate_messages_tokens, estimate_text_tokens
from app.generation.schemas import EvidencePassage
from app.retrieval.bm25_index import tokenize_legal_text

SHORT_DOCUMENT_CHAR_THRESHOLD = 1500


class IdenticalDocumentsError(ValueError):
    """Raised when the same document UUID is provided for both comparison sides."""


class ComparisonDocumentNotFoundError(LookupError):
    """Raised when one or both selected comparison documents do not exist."""


@dataclass
class _SelectedEvidence:
    passages: list[Passage]
    evidence: list[EvidencePassage]
    coverage_mode: CoverageMode
    total_passages: int


def _passage_to_evidence(passage: Passage, evidence_id: str) -> EvidencePassage:
    doc = passage.document
    bench = doc.bench_label or doc.aws_bench
    pages = sorted({span.document_page.page_number for span in passage.page_spans})
    return EvidencePassage(
        evidence_id=evidence_id,
        passage_id=passage.id,
        document_id=doc.id,
        original_filename=doc.original_filename,
        local_filename=doc.local_filename,
        court=doc.court_name,
        year=doc.year,
        bench=bench,
        document_type=doc.document_type.value,
        commercial_status=doc.commercial_status.value,
        physical_page_numbers=pages,
        passage_text=passage.content,
    )


def _passage_token_cost(passage: Passage, prefix: str, tentative_idx: int) -> int:
    ev = _passage_to_evidence(passage, f"{prefix}{tentative_idx}")
    block = format_compare_evidence_block(ev)
    # +2 accounts for "\n\n" separator between blocks
    return estimate_text_tokens(block) + 2


def _even_spread_order(count: int) -> list[int]:
    """Return indices 0..count-1 ordered to span start, middle, and end evenly."""
    if count <= 0:
        return []
    ordered: list[int] = []
    seen: set[int] = set()
    # Recursive midpoint-style ordering gives good coverage at any truncation cutoff
    queue: list[tuple[int, int]] = [(0, count - 1)]
    while queue:
        lo, hi = queue.pop(0)
        if lo > hi:
            continue
        mid = (lo + hi) // 2
        if mid not in seen:
            seen.add(mid)
            ordered.append(mid)
        if lo <= mid - 1:
            queue.append((lo, mid - 1))
        if mid + 1 <= hi:
            queue.append((mid + 1, hi))
    return ordered


def _rank_middle_indices(
    middle_passages: list[Passage],
    focus: str | None,
) -> list[int]:
    """Order middle passage indices by document-scoped BM25 relevance or even spacing."""
    if not middle_passages:
        return []
    if focus and focus.strip():
        query_tokens = tokenize_legal_text(focus)
        corpus_tokens = [tokenize_legal_text(p.content) for p in middle_passages]
        if query_tokens and any(corpus_tokens):
            bm25 = BM25Okapi(corpus_tokens)
            scores = bm25.get_scores(query_tokens)
            if any(float(s) > 0.0 for s in scores):
                ranked = sorted(
                    range(len(middle_passages)),
                    key=lambda i: (-float(scores[i]), i),
                )
                return ranked
    return _even_spread_order(len(middle_passages))


def _select_indices_for_budget(
    *,
    passages: list[Passage],
    costs: list[int],
    doc_budget: int,
    focus: str | None,
) -> list[int]:
    """Select passage indices for one document preserving opening and closing chunks."""
    if not passages:
        return []

    total_cost = sum(costs)
    if total_cost <= doc_budget:
        return list(range(len(passages)))

    selected: set[int] = set()
    used_tokens = 0

    # Always preserve opening passage (chunk_index = 0) when it fits
    if costs[0] <= doc_budget:
        selected.add(0)
        used_tokens += costs[0]

    # Always preserve closing passage when available and it fits alongside opening
    last_idx = len(passages) - 1
    if last_idx > 0 and used_tokens + costs[last_idx] <= doc_budget:
        selected.add(last_idx)
        used_tokens += costs[last_idx]

    if len(passages) > 2:
        middle_passages = passages[1:-1]
        for rel_idx in _rank_middle_indices(middle_passages, focus):
            actual_idx = rel_idx + 1
            if actual_idx in selected:
                continue
            cost = costs[actual_idx]
            if used_tokens + cost <= doc_budget:
                selected.add(actual_idx)
                used_tokens += cost

    # Fallback: if nothing fit at all (e.g., giant chunk 0), allow smallest passage if it fits
    if not selected:
        smallest_idx = min(range(len(passages)), key=lambda i: costs[i])
        if costs[smallest_idx] <= doc_budget:
            selected.add(smallest_idx)

    return sorted(selected)


def _format_doc_meta_line(label: str, doc: Document, meta: DocumentMetadata | None) -> str:
    parts = [
        f"Judgment {label} ({doc.original_filename})",
        f"Court: {doc.court_name or 'unknown'}",
        f"Year: {doc.year or 'unknown'}",
    ]
    if doc.case_type or doc.case_number:
        parts.append(f"Case: {doc.case_type or ''} {doc.case_number or ''}".strip())
    if doc.case_title:
        parts.append(f"Title: {doc.case_title}")
    if meta and meta.judges:
        parts.append(f"Bench/Judges: {', '.join(meta.judges)}")
    if doc.disposal_nature:
        parts.append(f"Disposal: {doc.disposal_nature}")
    parts.append(
        f"Classification flags: document_type={doc.document_type.value}, "
        f"commercial_status={doc.commercial_status.value}"
    )
    return " | ".join(parts)


def _build_doc_summary(
    *,
    doc: Document,
    meta: DocumentMetadata | None,
    passages_supplied: int,
    total_passages: int,
    coverage_mode: CoverageMode,
) -> ComparisonDocumentSummary:
    return ComparisonDocumentSummary(
        document_id=doc.id,
        original_filename=doc.original_filename,
        court=doc.court_name,
        year=doc.year,
        bench=doc.bench_label or doc.aws_bench,
        case_type=doc.case_type,
        case_number=doc.case_number,
        case_title=doc.case_title,
        document_type=doc.document_type.value,
        commercial_status=doc.commercial_status.value,
        disposal_nature=doc.disposal_nature,
        judges=list(meta.judges) if meta and meta.judges else [],
        page_count=doc.page_count,
        passages_supplied=passages_supplied,
        total_passages=total_passages,
        coverage_mode=coverage_mode,
    )


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


class DocumentComparisonService:
    """Orchestrates document-scoped evidence selection, Groq comparison, and verification."""

    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: sessionmaker[Session],
        client_factory: Callable[[Settings], GroqAnswerClient] = create_groq_client,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._client_factory = client_factory

    def compare_documents(
        self,
        *,
        document_a_id: uuid.UUID,
        document_b_id: uuid.UUID,
        focus: str | None = None,
    ) -> CompareDocumentsResponse:
        """Compare two judgments strictly from their PostgreSQL passages and provenance."""
        if document_a_id == document_b_id:
            raise IdenticalDocumentsError(
                "Select two different judgment documents for comparison."
            )

        cleaned_focus = focus.strip() if focus and focus.strip() else None
        started = time.perf_counter()

        with self._session_factory() as session:
            doc_repo = DocumentRepository(session)
            meta_repo = DocumentMetadataRepository(session)
            passage_repo = PassageRepository(session)

            doc_a = doc_repo.get_by_id(document_a_id)
            doc_b = doc_repo.get_by_id(document_b_id)
            if doc_a is None:
                raise ComparisonDocumentNotFoundError(
                    f"Judgment A ({document_a_id}) was not found."
                )
            if doc_b is None:
                raise ComparisonDocumentNotFoundError(
                    f"Judgment B ({document_b_id}) was not found."
                )

            meta_a = meta_repo.get_current_for_document(document_a_id)
            meta_b = meta_repo.get_current_for_document(document_b_id)

            raw_passages_a = passage_repo.list_by_document_with_provenance(document_a_id)
            raw_passages_b = passage_repo.list_by_document_with_provenance(document_b_id)

        usable_a = [
            p for p in raw_passages_a if p.content and p.content.strip() and p.page_spans
        ]
        usable_b = [
            p for p in raw_passages_b if p.content and p.content.strip() and p.page_spans
        ]

        case_details_summary = (
            f"{_format_doc_meta_line('A', doc_a, meta_a)}\n"
            f"{_format_doc_meta_line('B', doc_b, meta_b)}"
        )

        # Short-circuit without invoking Groq when either source lacks usable extracted text
        unusable_reasons = self._check_source_readiness(
            doc_a=doc_a,
            doc_b=doc_b,
            usable_a=usable_a,
            usable_b=usable_b,
        )
        if unusable_reasons:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return self._build_unusable_response(
                doc_a=doc_a,
                doc_b=doc_b,
                meta_a=meta_a,
                meta_b=meta_b,
                total_a=len(raw_passages_a),
                total_b=len(raw_passages_b),
                usable_a_count=len(usable_a),
                usable_b_count=len(usable_b),
                focus=cleaned_focus,
                case_details_summary=case_details_summary,
                reasons=unusable_reasons,
                latency_ms=elapsed_ms,
            )

        selected_a, selected_b, messages = self._select_evidence_within_budget(
            passages_a=usable_a,
            passages_b=usable_b,
            focus=cleaned_focus,
        )

        # Authoritative map restricted exclusively to selected A and B passages
        evidence_by_id: dict[str, EvidencePassage] = {}
        db_passages_by_id: dict[int, Passage] = {}
        for ev, p in zip(selected_a.evidence, selected_a.passages):
            evidence_by_id[ev.evidence_id] = ev
            db_passages_by_id[p.id] = p
        for ev, p in zip(selected_b.evidence, selected_b.passages):
            evidence_by_id[ev.evidence_id] = ev
            db_passages_by_id[p.id] = p

        client = self._client_factory(self._settings)
        raw_response = client.generate_structured_output(messages, LLMCompareRawResponse)

        validation = validate_and_ground_comparison(
            raw=raw_response,
            document_a_id=document_a_id,
            document_b_id=document_b_id,
            evidence_by_id=evidence_by_id,
            db_passages_by_id=db_passages_by_id,
            case_details_summary=case_details_summary,
        )

        limitations = list(validation.limitations)
        limitations.extend(
            self._build_corpus_and_coverage_caveats(
                doc_a=doc_a,
                doc_b=doc_b,
                usable_a=usable_a,
                usable_b=usable_b,
                selected_a=selected_a,
                selected_b=selected_b,
            )
        )
        limitations = _dedupe_preserve(limitations)

        elapsed_ms = int((time.perf_counter() - started) * 1000)

        return CompareDocumentsResponse(
            document_a=_build_doc_summary(
                doc=doc_a,
                meta=meta_a,
                passages_supplied=len(selected_a.passages),
                total_passages=selected_a.total_passages,
                coverage_mode=selected_a.coverage_mode,
            ),
            document_b=_build_doc_summary(
                doc=doc_b,
                meta=meta_b,
                passages_supplied=len(selected_b.passages),
                total_passages=selected_b.total_passages,
                coverage_mode=selected_b.coverage_mode,
            ),
            focus=cleaned_focus,
            case_details=validation.case_details,
            material_facts=validation.material_facts,
            legal_issues=validation.legal_issues,
            parties_arguments=validation.parties_arguments,
            court_reasoning=validation.court_reasoning,
            decision_and_outcome=validation.decision_and_outcome,
            statutes_and_sections=validation.statutes_and_sections,
            similarities=validation.similarities,
            differences=validation.differences,
            overall_comparison=validation.overall_comparison,
            abstained=validation.abstained,
            confidence=validation.confidence,
            limitations=limitations,
            model_name=client.model_name,
            latency_ms=elapsed_ms,
        )

    @staticmethod
    def _check_source_readiness(
        *,
        doc_a: Document,
        doc_b: Document,
        usable_a: list[Passage],
        usable_b: list[Passage],
    ) -> list[str]:
        reasons: list[str] = []
        for label, doc, usable in (("A", doc_a, usable_a), ("B", doc_b, usable_b)):
            if doc.needs_ocr:
                reasons.append(
                    f"Judgment {label} ({doc.original_filename}) is flagged needs_ocr=True and lacks reliable extracted text."
                )
            elif doc.processing_status != ProcessingStatus.CHUNKED:
                reasons.append(
                    f"Judgment {label} ({doc.original_filename}) has processing_status={doc.processing_status.value} and is not ready for passage comparison."
                )
            elif not usable:
                reasons.append(
                    f"Judgment {label} ({doc.original_filename}) has zero usable passages with physical page provenance."
                )
        return reasons

    def _build_unusable_response(
        self,
        *,
        doc_a: Document,
        doc_b: Document,
        meta_a: DocumentMetadata | None,
        meta_b: DocumentMetadata | None,
        total_a: int,
        total_b: int,
        usable_a_count: int,
        usable_b_count: int,
        focus: str | None,
        case_details_summary: str,
        reasons: list[str],
        latency_ms: int,
    ) -> CompareDocumentsResponse:
        cov_a: CoverageMode = "unavailable" if usable_a_count == 0 or doc_a.needs_ocr else "full_document"
        cov_b: CoverageMode = "unavailable" if usable_b_count == 0 or doc_b.needs_ocr else "full_document"
        return CompareDocumentsResponse(
            document_a=_build_doc_summary(
                doc=doc_a,
                meta=meta_a,
                passages_supplied=0,
                total_passages=total_a,
                coverage_mode=cov_a,
            ),
            document_b=_build_doc_summary(
                doc=doc_b,
                meta=meta_b,
                passages_supplied=0,
                total_passages=total_b,
                coverage_mode=cov_b,
            ),
            focus=focus,
            case_details=CaseDetailsComparisonSection(
                summary=case_details_summary,
                judgment_a=VerifiedCaseDetailsSide(),
                judgment_b=VerifiedCaseDetailsSide(),
            ),
            material_facts=TextComparisonSection(
                judgment_a=VerifiedTextSide(),
                judgment_b=VerifiedTextSide(),
            ),
            legal_issues=PointsComparisonSection(
                judgment_a=VerifiedPointsSide(),
                judgment_b=VerifiedPointsSide(),
            ),
            parties_arguments=TextComparisonSection(
                judgment_a=VerifiedTextSide(),
                judgment_b=VerifiedTextSide(),
            ),
            court_reasoning=TextComparisonSection(
                judgment_a=VerifiedTextSide(),
                judgment_b=VerifiedTextSide(),
            ),
            decision_and_outcome=TextComparisonSection(
                judgment_a=VerifiedTextSide(),
                judgment_b=VerifiedTextSide(),
            ),
            statutes_and_sections=PointsComparisonSection(
                judgment_a=VerifiedPointsSide(),
                judgment_b=VerifiedPointsSide(),
            ),
            similarities=[],
            differences=[],
            overall_comparison=OverallComparisonSection(
                summary=(
                    "Cannot compare the selected documents: one or both judgments lack usable "
                    "extracted passages or require OCR."
                ),
                citations=[],
            ),
            abstained=True,
            confidence="low",
            limitations=reasons,
            model_name=self._settings.resolved_groq_model,
            latency_ms=latency_ms,
        )

    def _select_evidence_within_budget(
        self,
        *,
        passages_a: list[Passage],
        passages_b: list[Passage],
        focus: str | None,
    ) -> tuple[_SelectedEvidence, _SelectedEvidence, list[dict[str, str]]]:
        """Select passages for A and B within Groq request budget, preserving A/B balance."""
        completion_reserve = self._settings.resolved_groq_max_tokens
        request_budget = self._settings.resolved_groq_request_budget
        overhead_tokens = estimate_compare_prompt_overhead(focus=focus)
        available_evidence_tokens = request_budget - completion_reserve - overhead_tokens

        if available_evidence_tokens <= 0:
            raise GroqConfigError(
                f"Configured request budget ({request_budget} tokens) is too small for "
                f"comparison prompt overhead ({overhead_tokens}) and completion reserve ({completion_reserve})."
            )

        costs_a = [_passage_token_cost(p, "A", i + 1) for i, p in enumerate(passages_a)]
        costs_b = [_passage_token_cost(p, "B", i + 1) for i, p in enumerate(passages_b)]
        full_tokens_a = sum(costs_a)
        full_tokens_b = sum(costs_b)
        half_budget = available_evidence_tokens // 2

        # Allocate unused capacity from a short judgment to the longer judgment
        if full_tokens_a + full_tokens_b <= available_evidence_tokens:
            budget_a = full_tokens_a
            budget_b = full_tokens_b
        elif full_tokens_a <= half_budget:
            budget_a = full_tokens_a
            budget_b = available_evidence_tokens - full_tokens_a
        elif full_tokens_b <= half_budget:
            budget_b = full_tokens_b
            budget_a = available_evidence_tokens - full_tokens_b
        else:
            budget_a = half_budget
            budget_b = available_evidence_tokens - half_budget

        idx_a = _select_indices_for_budget(
            passages=passages_a,
            costs=costs_a,
            doc_budget=budget_a,
            focus=focus,
        )
        idx_b = _select_indices_for_budget(
            passages=passages_b,
            costs=costs_b,
            doc_budget=budget_b,
            focus=focus,
        )

        # Recompute final prompt tokens and trim if estimation rounding pushes total above budget
        while idx_a and idx_b:
            ev_a = [
                _passage_to_evidence(passages_a[i], f"A{rank}")
                for rank, i in enumerate(idx_a, start=1)
            ]
            ev_b = [
                _passage_to_evidence(passages_b[i], f"B{rank}")
                for rank, i in enumerate(idx_b, start=1)
            ]
            messages = build_compare_messages(
                evidence_a=ev_a,
                evidence_b=ev_b,
                focus=focus,
            )
            estimated_total = estimate_messages_tokens(messages) + completion_reserve
            if estimated_total <= request_budget:
                sel_a = _SelectedEvidence(
                    passages=[passages_a[i] for i in idx_a],
                    evidence=ev_a,
                    coverage_mode=(
                        "full_document" if len(idx_a) == len(passages_a) else "sampled"
                    ),
                    total_passages=len(passages_a),
                )
                sel_b = _SelectedEvidence(
                    passages=[passages_b[i] for i in idx_b],
                    evidence=ev_b,
                    coverage_mode=(
                        "full_document" if len(idx_b) == len(passages_b) else "sampled"
                    ),
                    total_passages=len(passages_b),
                )
                return (sel_a, sel_b, messages)

            # Drop a middle chunk from whichever document currently consumes more indices/tokens
            tok_a = sum(costs_a[i] for i in idx_a)
            tok_b = sum(costs_b[i] for i in idx_b)
            drop_from_a = (len(idx_a) > 1 and tok_a >= tok_b) or len(idx_b) == 1
            target = idx_a if drop_from_a else idx_b
            if len(target) <= 1:
                break
            if len(target) > 2:
                # Pop middle element before touching opening (0) or closing (-1)
                target.pop(len(target) // 2)
            else:
                target.pop()

        raise GroqConfigError(
            f"Minimum passages from both judgments exceed the configured {request_budget}-token Groq budget."
        )

    def _build_corpus_and_coverage_caveats(
        self,
        *,
        doc_a: Document,
        doc_b: Document,
        usable_a: list[Passage],
        usable_b: list[Passage],
        selected_a: _SelectedEvidence,
        selected_b: _SelectedEvidence,
    ) -> list[str]:
        caveats: list[str] = []
        for label, doc, usable, sel in (
            ("A", doc_a, usable_a, selected_a),
            ("B", doc_b, usable_b, selected_b),
        ):
            if sel.coverage_mode == "sampled":
                caveats.append(
                    f"Partial coverage for Judgment {label} ({doc.original_filename}): "
                    f"supplied {len(sel.passages)} of {sel.total_passages} passages within "
                    f"the {self._settings.resolved_groq_request_budget}-token Groq request budget."
                )
            total_chars = sum(len(p.content) for p in usable)
            if total_chars < SHORT_DOCUMENT_CHAR_THRESHOLD:
                caveats.append(
                    f"Judgment {label} ({doc.original_filename}) contains limited text "
                    f"({total_chars} characters across {len(usable)} passage(s)); "
                    "brief or procedural orders may omit facts, arguments, or statutory analysis."
                )
            if doc.document_type.value == "unknown":
                caveats.append(
                    f"Judgment {label} ({doc.original_filename}) has document_type='unknown' "
                    "and is not verified as a final judgment."
                )
            if doc.commercial_status.value in ("candidate", "unverified"):
                caveats.append(
                    f"Judgment {label} ({doc.original_filename}) has "
                    f"commercial_status='{doc.commercial_status.value}' and is not human-verified."
                )
        return caveats
