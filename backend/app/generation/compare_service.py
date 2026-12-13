"""Document-scoped grounded comparison service for two selected judgments."""

from __future__ import annotations

import inspect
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
from app.generation.prompt_builder import (
    estimate_messages_tokens,
    estimate_text_tokens,
    split_verbatim_excerpts,
)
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


def _passage_to_evidence(
    passage: Passage,
    evidence_id: str,
    *,
    override_text: str | None = None,
) -> EvidencePassage:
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
        passage_text=override_text if override_text is not None else passage.content,
    )


def _passage_token_cost(
    passage: Passage,
    prefix: str,
    tentative_idx: int,
    *,
    override_text: str | None = None,
) -> int:
    ev = _passage_to_evidence(
        passage,
        f"{prefix}{tentative_idx}",
        override_text=override_text,
    )
    block = format_compare_evidence_block(ev, include_doc_attrs=False)
    # +2 accounts for "\n\n" separator between blocks
    return estimate_text_tokens(block) + 2


_SALIENCE_GROUPS: tuple[tuple[float, tuple[str, ...]], ...] = (
    # Facts & commercial dispute subject matter
    (
        1.4,
        (
            "facts",
            "contract",
            "agreement",
            "bank guarantee",
            "crore",
            "crores",
            "lakhs",
            "rs.",
            "dispute",
            "invoked",
            "invocation",
            "encashed",
            "terminated",
            "default",
            "metro",
            "metro stations",
            "elevated",
            "stations",
            "highway",
            "viaduct",
            "clause",
            "arbitration agreement",
            "three member",
        ),
    ),
    # Party/counsel submissions and framed issues
    (
        1.5,
        (
            "submissions",
            "submitted",
            "contended",
            "contention",
            "argued",
            "urged",
            "relies upon",
            "grievance",
            "issue",
            "whether",
            "prayer",
            "infructuous",
        ),
    ),
    # Core legal reasoning, principles & tribunal directions
    (
        1.8,
        (
            "legal principle",
            "principles",
            "fraud",
            "special equit",
            "irretrievable",
            "unconditional",
            "irrevocable",
            "perversity",
            "arbitrariness",
            "jurisdiction",
            "discretion",
            "held",
            "reasoning",
            "consent",
            "agreed",
            "arbitral tribunal",
            "presiding arbitrator",
            "interfere",
            "patent illegality",
        ),
    ),
    # Statutory references
    (
        1.2,
        (
            "section ",
            "act, 1996",
            "commercial courts act",
            "r/w",
            "article ",
        ),
    ),
    # Final decision / procedural outcome
    (
        1.7,
        (
            "disposed",
            "dismissed",
            "allowed",
            "set aside",
            "vacated",
            "no order as to costs",
            "injunction",
            "directions",
            "impugned order",
        ),
    ),
)

_BOILERPLATE_MARKERS: tuple[str, ...] = (
    "digitally signed",
    "signature not verified",
    "mhc.tn.gov.in",
    "mezzanine floor",
    "solitaire plaza",
    "for appellant",
    "for respondents",
    "water mark",
)


def _legal_salience_score(text: str) -> float:
    """Score legal research substance vs. repetitive address/signature boilerplate."""
    lowered = text.lower()
    score = 0.0
    categories_hit = 0
    for weight, terms in _SALIENCE_GROUPS:
        hits = sum(1 for term in terms if term in lowered)
        if hits:
            categories_hit += 1
            score += weight * min(hits, 4)
    # Multi-category coverage rewards rich analytical/factual passages over repetitive clauses
    score += categories_hit * 1.5
    boilerplate_hits = sum(1 for marker in _BOILERPLATE_MARKERS if marker in lowered)
    score -= boilerplate_hits * 1.6
    return score


def _compact_passage_text(
    passage: Passage,
    *,
    is_opening: bool,
    is_closing: bool,
    focus: str | None,
    max_segments: int = 3,
) -> str:
    """Select the highest-salience contiguous verbatim segments from an oversized passage."""
    segments = split_verbatim_excerpts(passage.content, max_chars=520)
    if len(segments) <= max_segments:
        return passage.content

    focus_tokens = tokenize_legal_text(focus) if focus and focus.strip() else []
    bm25_scores: list[float] = [0.0] * len(segments)
    if focus_tokens:
        seg_tokens = [tokenize_legal_text(seg) for seg in segments]
        if any(seg_tokens):
            bm25 = BM25Okapi(seg_tokens)
            bm25_scores = [float(s) for s in bm25.get_scores(focus_tokens)]

    def _seg_score(idx: int) -> float:
        base = _legal_salience_score(segments[idx]) + (2.5 * bm25_scores[idx])
        if is_opening and idx == 0:
            base += 5.0
        if is_closing and idx == len(segments) - 1:
            base += 1.5
        return base

    must_keep: set[int] = set()
    if is_opening:
        must_keep.add(0)
    elif focus_tokens and any(s > 0.0 for s in bm25_scores):
        best_focus_idx = max(range(len(segments)), key=lambda i: (bm25_scores[i], -i))
        must_keep.add(best_focus_idx)

    ranked = sorted(range(len(segments)), key=lambda i: (-_seg_score(i), i))
    chosen: set[int] = set(must_keep)
    for idx in ranked:
        if len(chosen) >= max_segments:
            break
        chosen.add(idx)

    return "\n\n".join(segments[i] for i in sorted(chosen))


def _even_spread_order(count: int) -> list[int]:
    """Return indices 0..count-1 ordered to span start, middle, and end evenly."""
    if count <= 0:
        return []
    ordered: list[int] = []
    seen: set[int] = set()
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
    """Order middle passages by focus BM25 + legal comparison salience, never blindly."""
    if not middle_passages:
        return []

    salience_scores = [_legal_salience_score(p.content) for p in middle_passages]
    n = len(middle_passages)
    spread_ranks = {idx: pos for pos, idx in enumerate(_even_spread_order(n))}

    if focus and focus.strip():
        query_tokens = tokenize_legal_text(focus)
        corpus_tokens = [tokenize_legal_text(p.content) for p in middle_passages]
        if query_tokens and any(corpus_tokens):
            bm25 = BM25Okapi(corpus_tokens)
            scores = bm25.get_scores(query_tokens)
            if any(float(s) > 0.0 for s in scores):
                return sorted(
                    range(n),
                    key=lambda i: (-float(scores[i]), -salience_scores[i], spread_ranks[i], i),
                )

    return sorted(
        range(n),
        key=lambda i: (-salience_scores[i], spread_ranks[i], i),
    )


def _select_indices_for_budget(
    *,
    passages: list[Passage],
    costs: list[int],
    doc_budget: int,
    focus: str | None,
) -> list[int]:
    """Select passage indices for one document preserving opening, closing, and salient middle."""
    if not passages:
        return []

    total_cost = sum(costs)
    if total_cost <= doc_budget:
        return list(range(len(passages)))

    selected: set[int] = set()
    used_tokens = 0

    # Preserve opening passage (chunk_index = 0) when it fits
    if costs[0] <= doc_budget:
        selected.add(0)
        used_tokens += costs[0]

    # Preserve closing passage when available and it fits alongside opening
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

    # Fallback: if giant chunk 0 prevented selection, allow smallest passage that fits
    if not selected:
        smallest_idx = min(range(len(passages)), key=lambda i: costs[i])
        if costs[smallest_idx] <= doc_budget:
            selected.add(smallest_idx)

    return sorted(selected)


def _rank_all_candidates_for_side(
    passages: list[Passage],
    focus: str | None,
) -> list[int]:
    """Return full-document preference order (opening, closing, then ranked middle)."""
    if not passages:
        return []
    order: list[int] = [0]
    if len(passages) > 1:
        order.append(len(passages) - 1)
    if len(passages) > 2:
        order.extend(rel_idx + 1 for rel_idx in _rank_middle_indices(passages[1:-1], focus))
    return order


def _redistribute_unused_budget(
    *,
    idx_a: list[int],
    idx_b: list[int],
    passages_a: list[Passage],
    passages_b: list[Passage],
    costs_a: list[int],
    costs_b: list[int],
    available_tokens: int,
    focus: str | None,
) -> tuple[list[int], list[int]]:
    """Fill leftover global evidence tokens across both sides until no passage fits."""
    set_a = set(idx_a)
    set_b = set(idx_b)
    used_tokens = sum(costs_a[i] for i in set_a) + sum(costs_b[i] for i in set_b)
    remaining = available_tokens - used_tokens
    if remaining <= 0:
        return sorted(set_a), sorted(set_b)

    order_a = _rank_all_candidates_for_side(passages_a, focus)
    order_b = _rank_all_candidates_for_side(passages_b, focus)

    while True:
        cand_a = next((i for i in order_a if i not in set_a and costs_a[i] <= remaining), None)
        cand_b = next((i for i in order_b if i not in set_b and costs_b[i] <= remaining), None)
        if cand_a is None and cand_b is None:
            break

        # Prioritize the side with fewer selected passages (or smaller share used)
        pick_a = False
        if cand_a is not None and cand_b is not None:
            if len(set_a) < len(set_b):
                pick_a = True
            elif len(set_b) < len(set_a):
                pick_a = False
            else:
                share_a = sum(costs_a[i] for i in set_a)
                share_b = sum(costs_b[i] for i in set_b)
                pick_a = share_a <= share_b
        elif cand_a is not None:
            pick_a = True

        if pick_a and cand_a is not None:
            set_a.add(cand_a)
            remaining -= costs_a[cand_a]
        elif cand_b is not None:
            set_b.add(cand_b)
            remaining -= costs_b[cand_b]

    return sorted(set_a), sorted(set_b)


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
        compare_max_tokens = self._settings.resolved_groq_compare_max_tokens
        gen_fn = client.generate_structured_output
        if "max_tokens" in inspect.signature(gen_fn).parameters:
            raw_response = gen_fn(
                messages,
                LLMCompareRawResponse,
                max_tokens=compare_max_tokens,
            )
        else:
            raw_response = gen_fn(messages, LLMCompareRawResponse)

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
        """Select passages and redistribute unused tokens across A and B within budget."""
        completion_reserve = self._settings.resolved_groq_compare_max_tokens
        request_budget = self._settings.resolved_groq_request_budget
        overhead_tokens = estimate_compare_prompt_overhead(focus=focus)
        available_evidence_tokens = request_budget - completion_reserve - overhead_tokens

        if available_evidence_tokens <= 0:
            raise GroqConfigError(
                f"Configured request budget ({request_budget} tokens) is too small for "
                f"comparison prompt overhead ({overhead_tokens}) and completion reserve ({completion_reserve})."
            )

        def _plan_selection(
            texts_a: list[str],
            texts_b: list[str],
        ) -> tuple[list[int], list[int]]:
            costs_a = [
                _passage_token_cost(p, "A", i + 1, override_text=texts_a[i])
                for i, p in enumerate(passages_a)
            ]
            costs_b = [
                _passage_token_cost(p, "B", i + 1, override_text=texts_b[i])
                for i, p in enumerate(passages_b)
            ]
            full_tokens_a = sum(costs_a)
            full_tokens_b = sum(costs_b)
            half_budget = available_evidence_tokens // 2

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

            init_a = _select_indices_for_budget(
                passages=passages_a,
                costs=costs_a,
                doc_budget=budget_a,
                focus=focus,
            )
            init_b = _select_indices_for_budget(
                passages=passages_b,
                costs=costs_b,
                doc_budget=budget_b,
                focus=focus,
            )
            return _redistribute_unused_budget(
                idx_a=init_a,
                idx_b=init_b,
                passages_a=passages_a,
                passages_b=passages_b,
                costs_a=costs_a,
                costs_b=costs_b,
                available_tokens=available_evidence_tokens,
                focus=focus,
            )

        full_texts_a = [p.content for p in passages_a]
        full_texts_b = [p.content for p in passages_b]
        idx_a, idx_b = _plan_selection(full_texts_a, full_texts_b)
        active_texts_a = full_texts_a
        active_texts_b = full_texts_b

        # When full passages leave multi-passage judgments under-covered (e.g. only 2 chunks),
        # trim boilerplate/oversized chunks to salient verbatim segments so key middle chunks fit.
        under_covered_a = len(passages_a) > 2 and len(idx_a) < min(4, len(passages_a))
        under_covered_b = len(passages_b) > 2 and len(idx_b) < min(5, len(passages_b))
        if under_covered_a or under_covered_b:
            def _seg_limit(p: Passage, is_open: bool, is_close: bool) -> int:
                if not is_open and not is_close and len(p.content) >= 2600:
                    return 2
                return 3

            comp_texts_a = [
                _compact_passage_text(
                    p,
                    is_opening=(i == 0),
                    is_closing=(i == len(passages_a) - 1),
                    focus=focus,
                    max_segments=_seg_limit(p, i == 0, i == len(passages_a) - 1),
                )
                if len(passages_a) > 2
                else p.content
                for i, p in enumerate(passages_a)
            ]
            comp_texts_b = [
                _compact_passage_text(
                    p,
                    is_opening=(i == 0),
                    is_closing=(i == len(passages_b) - 1),
                    focus=focus,
                    max_segments=_seg_limit(p, i == 0, i == len(passages_b) - 1),
                )
                if len(passages_b) > 2
                else p.content
                for i, p in enumerate(passages_b)
            ]
            c_idx_a, c_idx_b = _plan_selection(comp_texts_a, comp_texts_b)
            if (len(c_idx_a) + len(c_idx_b)) > (len(idx_a) + len(idx_b)) and len(c_idx_a) >= len(idx_a) and len(c_idx_b) >= len(idx_b):
                idx_a, idx_b = c_idx_a, c_idx_b
                active_texts_a, active_texts_b = comp_texts_a, comp_texts_b

        costs_a = [
            _passage_token_cost(p, "A", i + 1, override_text=active_texts_a[i])
            for i, p in enumerate(passages_a)
        ]
        costs_b = [
            _passage_token_cost(p, "B", i + 1, override_text=active_texts_b[i])
            for i, p in enumerate(passages_b)
        ]

        # Recompute final prompt tokens and trim if estimation rounding pushes total above budget
        while idx_a and idx_b:
            ev_a = [
                _passage_to_evidence(
                    passages_a[i],
                    f"A{rank}",
                    override_text=active_texts_a[i],
                )
                for rank, i in enumerate(idx_a, start=1)
            ]
            ev_b = [
                _passage_to_evidence(
                    passages_b[i],
                    f"B{rank}",
                    override_text=active_texts_b[i],
                )
                for rank, i in enumerate(idx_b, start=1)
            ]
            messages = build_compare_messages(
                evidence_a=ev_a,
                evidence_b=ev_b,
                focus=focus,
            )
            estimated_total = estimate_messages_tokens(messages) + completion_reserve
            if estimated_total <= request_budget:
                trimmed_a = any(active_texts_a[i] != passages_a[i].content for i in idx_a)
                trimmed_b = any(active_texts_b[i] != passages_b[i].content for i in idx_b)
                sel_a = _SelectedEvidence(
                    passages=[passages_a[i] for i in idx_a],
                    evidence=ev_a,
                    coverage_mode=(
                        "full_document"
                        if len(idx_a) == len(passages_a) and not trimmed_a
                        else "sampled"
                    ),
                    total_passages=len(passages_a),
                )
                sel_b = _SelectedEvidence(
                    passages=[passages_b[i] for i in idx_b],
                    evidence=ev_b,
                    coverage_mode=(
                        "full_document"
                        if len(idx_b) == len(passages_b) and not trimmed_b
                        else "sampled"
                    ),
                    total_passages=len(passages_b),
                )
                return (sel_a, sel_b, messages)

            tok_a = sum(costs_a[i] for i in idx_a)
            tok_b = sum(costs_b[i] for i in idx_b)
            drop_from_a = (len(idx_a) > 1 and tok_a >= tok_b) or len(idx_b) == 1
            target = idx_a if drop_from_a else idx_b
            src_passages = passages_a if drop_from_a else passages_b
            if len(target) <= 1:
                break
            if len(target) > 2:
                # Drop lowest-salience middle element before touching opening (0) or closing (-1)
                middle_ranked = [
                    rel_idx + 1
                    for rel_idx in _rank_middle_indices(src_passages[1:-1], focus)
                ]
                drop_cand = next(
                    (idx for idx in reversed(middle_ranked) if idx in target),
                    target[len(target) // 2],
                )
                target.remove(drop_cand)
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
