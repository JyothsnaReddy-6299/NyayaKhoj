"""Secure PDF path validation and PyMuPDF page/excerpt highlight resolution."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.repositories import DocumentRepository, PassageRepository

_CONTROL_OR_QUOTE_RE = re.compile(r'[\x00-\x1f\x7f"\\/:*?<>|]+')
_WS_RE = re.compile(r"\s+")


class DocumentAccessError(Exception):
    """Base error for document PDF retrieval and highlight lookup."""


class DocumentNotFoundError(DocumentAccessError):
    """Raised when document or passage record is absent or mismatched."""


class DocumentPathSecurityError(DocumentAccessError):
    """Raised when a document path escapes DATASET_ROOT or is not a PDF."""


class DocumentFileMissingError(DocumentAccessError):
    """Raised when the document exists in DB but its PDF file is missing on disk."""


@dataclass(frozen=True)
class NormalizedRect:
    """Bounding box normalized to [0, 1] relative to PDF page dimensions."""

    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class PageHighlightResult:
    """Highlight boxes and exact text provenance for a single 1-based physical PDF page."""

    page_number: int
    page_start_char: int | None
    page_end_char: int | None
    rects: list[NormalizedRect]
    fallback_text: str | None
    match_status: str


@dataclass(frozen=True)
class DocumentHighlightsResult:
    """Complete highlight response returned by GET /api/v1/documents/{id}/highlights."""

    document_id: uuid.UUID
    passage_id: int
    original_filename: str
    mode: str
    excerpt_matched_in_passage: bool | None
    target_pages: list[int]
    pages: list[PageHighlightResult]


def sanitize_inline_filename(filename: str | None) -> str:
    """Return a safe inline PDF filename stripped of path separators and quotes."""
    raw_name = Path((filename or "judgment.pdf").strip()).name
    cleaned = _CONTROL_OR_QUOTE_RE.sub("_", raw_name).strip(" ._")
    if not cleaned:
        return "judgment.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def resolve_safe_document_path(dataset_root: Path, relative_path: str) -> Path:
    """Resolve documents.relative_path inside dataset_root with strict traversal guards."""
    rel_clean = (relative_path or "").strip()
    if not rel_clean:
        raise DocumentPathSecurityError("Access denied: invalid document path.")

    rel_candidate = Path(rel_clean)
    if rel_candidate.is_absolute():
        raise DocumentPathSecurityError("Access denied: invalid document path.")

    root_resolved = dataset_root.resolve()
    target_resolved = (root_resolved / rel_candidate).resolve()

    if not target_resolved.is_relative_to(root_resolved):
        raise DocumentPathSecurityError("Access denied: document path outside allowed corpus.")

    if target_resolved.suffix.lower() != ".pdf":
        raise DocumentPathSecurityError("Access denied: requested resource is not a PDF.")

    if not target_resolved.is_file():
        raise DocumentFileMissingError("Original judgment PDF file is unavailable.")

    return target_resolved


def _clip_norm_rect(rect: pymupdf.Rect, page_width: float, page_height: float) -> NormalizedRect | None:
    if page_width <= 0 or page_height <= 0:
        return None
    x0 = max(0.0, min(1.0, float(rect.x0) / page_width))
    y0 = max(0.0, min(1.0, float(rect.y0) / page_h_safe(page_height)))
    x1 = max(0.0, min(1.0, float(rect.x1) / page_width))
    y1 = max(0.0, min(1.0, float(rect.y1) / page_h_safe(page_height)))
    if x1 <= x0 or y1 <= y0:
        return None
    return NormalizedRect(
        x0=round(x0, 5),
        y0=round(y0, 5),
        x1=round(x1, 5),
        y1=round(y1, 5),
    )


def page_h_safe(height: float) -> float:
    return height if height > 0 else 1.0


def _dedupe_rects(rects: list[NormalizedRect]) -> list[NormalizedRect]:
    seen: set[tuple[float, float, float, float]] = set()
    unique: list[NormalizedRect] = []
    for r in rects:
        key = (r.x0, r.y0, r.x1, r.y1)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def _search_page_rects(page: pymupdf.Page, text_slice: str, *, max_lines: int = 40) -> list[NormalizedRect]:
    """Search a physical PyMuPDF page for text_slice and return normalized [0,1] boxes."""
    cleaned_single = _WS_RE.sub(" ", text_slice).strip()
    if not cleaned_single:
        return []

    page_rect = page.rect
    width = float(page_rect.width)
    height = float(page_rect.height)
    raw_rects: list[pymupdf.Rect] = []

    # 1. Try whole contiguous normalized phrase first for short/medium excerpts
    if len(cleaned_single) <= 600:
        raw_rects = page.search_for(cleaned_single)

    # 2. Fallback to meaningful individual lines when wrapped text crosses headers/footers
    if not raw_rects:
        lines = [
            _WS_RE.sub(" ", line).strip()
            for line in text_slice.splitlines()
            if _WS_RE.sub(" ", line).strip()
        ]
        significant_lines = [line for line in lines if len(line) >= 12]
        if not significant_lines and lines:
            longest = max(lines, key=len)
            if len(longest) >= 4:
                significant_lines = [longest]

        for line in significant_lines[:max_lines]:
            raw_rects.extend(page.search_for(line))

    normalized: list[NormalizedRect] = []
    for r in raw_rects:
        norm = _clip_norm_rect(r, width, height)
        if norm is not None:
            normalized.append(norm)

    return _dedupe_rects(normalized)


def get_document_pdf_info(
    *,
    document_id: uuid.UUID,
    settings: Settings,
    session_factory: sessionmaker[Session],
) -> tuple[Path, str]:
    """Fetch document record by UUID and resolve its safe on-disk PDF path and filename."""
    with session_factory() as session:
        doc = DocumentRepository(session).get_by_id(document_id)
        if doc is None:
            raise DocumentNotFoundError("Requested document was not found.")
        relative_path = doc.relative_path
        safe_filename = sanitize_inline_filename(doc.original_filename)

    safe_path = resolve_safe_document_path(settings.dataset_root, relative_path)
    return (safe_path, safe_filename)


def resolve_document_highlights(
    *,
    document_id: uuid.UUID,
    passage_id: int,
    excerpt: str | None,
    settings: Settings,
    session_factory: sessionmaker[Session],
) -> DocumentHighlightsResult:
    """Resolve physical PDF pages and normalized PyMuPDF bounding rects for a passage or excerpt."""
    with session_factory() as session:
        doc = DocumentRepository(session).get_by_id(document_id)
        if doc is None:
            raise DocumentNotFoundError("Requested document was not found.")

        passages = PassageRepository(session).get_by_ids_with_provenance([passage_id])
        passage = passages.get(passage_id)
        if passage is None or passage.document_id != document_id:
            raise DocumentNotFoundError("Passage was not found for the requested document.")

        spans_ordered = sorted(
            passage.page_spans,
            key=lambda s: s.document_page.page_number,
        )
        if not spans_ordered:
            raise DocumentNotFoundError("No physical page spans are recorded for this passage.")

        original_filename = doc.original_filename
        relative_path = doc.relative_path
        passage_content = passage.content
        span_snapshots = [
            {
                "page_number": span.document_page.page_number,
                "passage_start_char": span.passage_start_char,
                "passage_end_char": span.passage_end_char,
                "page_start_char": span.page_start_char,
                "page_end_char": span.page_end_char,
            }
            for span in spans_ordered
        ]

    safe_pdf_path = resolve_safe_document_path(settings.dataset_root, relative_path)

    trimmed_excerpt = excerpt.strip() if excerpt is not None else ""
    page_targets: list[dict[str, object]] = []
    mode: str
    excerpt_matched: bool | None = None

    if trimmed_excerpt:
        mode = "excerpt"
        matched_excerpt = excerpt if (excerpt is not None and excerpt in passage_content) else trimmed_excerpt
        match_idx = passage_content.find(matched_excerpt)
        if match_idx >= 0:
            excerpt_matched = True
            ex_start = match_idx
            ex_end = match_idx + len(matched_excerpt)
            for span in span_snapshots:
                p_start = int(span["passage_start_char"])
                p_end = int(span["passage_end_char"])
                ov_start = max(ex_start, p_start)
                ov_end = min(ex_end, p_end)
                if ov_end > ov_start:
                    offset_in_span = ov_start - p_start
                    slice_len = ov_end - ov_start
                    base_page_start = int(span["page_start_char"])
                    page_targets.append(
                        {
                            "page_number": int(span["page_number"]),
                            "page_start_char": base_page_start + offset_in_span,
                            "page_end_char": base_page_start + offset_in_span + slice_len,
                            "text_slice": passage_content[ov_start:ov_end],
                        }
                    )
        else:
            excerpt_matched = False
            # Do not fabricate coordinates when excerpt does not match passage.content
            for span in span_snapshots:
                page_targets.append(
                    {
                        "page_number": int(span["page_number"]),
                        "page_start_char": int(span["page_start_char"]),
                        "page_end_char": int(span["page_end_char"]),
                        "text_slice": "",
                        "fallback_override": trimmed_excerpt,
                    }
                )
    else:
        mode = "passage"
        for span in span_snapshots:
            p_start = int(span["passage_start_char"])
            p_end = int(span["passage_end_char"])
            page_targets.append(
                {
                    "page_number": int(span["page_number"]),
                    "page_start_char": int(span["page_start_char"]),
                    "page_end_char": int(span["page_end_char"]),
                    "text_slice": passage_content[p_start:p_end],
                }
            )

    page_results: list[PageHighlightResult] = []
    with pymupdf.open(safe_pdf_path) as pdf_doc:
        total_pdf_pages = len(pdf_doc)
        for item in page_targets:
            page_num = int(item["page_number"])
            p_start_char = int(item["page_start_char"])
            p_end_char = int(item["page_end_char"])
            text_slice = str(item["text_slice"])
            fallback_override = item.get("fallback_override")

            if page_num < 1 or page_num > total_pdf_pages:
                page_results.append(
                    PageHighlightResult(
                        page_number=page_num,
                        page_start_char=p_start_char,
                        page_end_char=p_end_char,
                        rects=[],
                        fallback_text=str(fallback_override or text_slice) or None,
                        match_status="page_out_of_range",
                    )
                )
                continue

            if not text_slice:
                page_results.append(
                    PageHighlightResult(
                        page_number=page_num,
                        page_start_char=p_start_char,
                        page_end_char=p_end_char,
                        rects=[],
                        fallback_text=str(fallback_override) if fallback_override else None,
                        match_status="excerpt_not_in_passage",
                    )
                )
                continue

            pdf_page = pdf_doc.load_page(page_num - 1)
            rects = _search_page_rects(pdf_page, text_slice)
            if rects:
                page_results.append(
                    PageHighlightResult(
                        page_number=page_num,
                        page_start_char=p_start_char,
                        page_end_char=p_end_char,
                        rects=rects,
                        fallback_text=None,
                        match_status="matched",
                    )
                )
            else:
                page_results.append(
                    PageHighlightResult(
                        page_number=page_num,
                        page_start_char=p_start_char,
                        page_end_char=p_end_char,
                        rects=[],
                        fallback_text=text_slice,
                        match_status="fallback_text",
                    )
                )

    target_pages = [p.page_number for p in page_results]
    return DocumentHighlightsResult(
        document_id=document_id,
        passage_id=passage_id,
        original_filename=original_filename,
        mode=mode,
        excerpt_matched_in_passage=excerpt_matched,
        target_pages=target_pages,
        pages=page_results,
    )
