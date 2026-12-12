"""Deterministic, page-aware passage chunker preserving exact character offsets.

Token-to-character approximation:
    1 token ~= 4 characters (deterministic approximation without external tokenizer models).
    Target passage size: ~700-900 tokens  -> min=2800, target=3200, max=3600 characters.
    Overlap: ~100-150 tokens             -> target overlap=500 characters (~125 tokens).
"""

import hashlib
import re
import uuid
from dataclasses import dataclass

from app.db.models.document_page import DocumentPage

CHARS_PER_TOKEN_APPROX = 4
MIN_CHUNK_CHARS = 2800
TARGET_CHUNK_CHARS = 3200
MAX_CHUNK_CHARS = 3600
OVERLAP_CHARS = 500
PAGE_SEPARATOR = "\n\n"

_SENTENCE_END_RE = re.compile(r"[.?!](?:\s+|\n|$)")


@dataclass(frozen=True)
class PageOffsetInterval:
    """Maps a single DocumentPage into the concatenated document clean-text stream."""

    document_page_id: uuid.UUID
    page_number: int
    doc_start_char: int
    doc_end_char: int


@dataclass(frozen=True)
class PageSpanSlice:
    """Exact page-relative character slice for one passage on one physical page."""

    document_page_id: uuid.UUID
    page_number: int
    passage_start_char: int
    passage_end_char: int
    page_start_char: int
    page_end_char: int


@dataclass(frozen=True)
class ChunkedPassage:
    """A deterministic text chunk with exact document and page-level offsets."""

    chunk_index: int
    content: str
    content_hash: str
    start_char: int
    end_char: int
    page_spans: list[PageSpanSlice]


def _build_document_stream(pages: list[DocumentPage]) -> tuple[str, list[PageOffsetInterval]]:
    """Join non-empty pages with PAGE_SEPARATOR and record exact document-level intervals."""
    parts: list[str] = []
    intervals: list[PageOffsetInterval] = []
    cursor = 0

    for page in pages:
        if not page.clean_text:
            continue
        if parts:
            parts.append(PAGE_SEPARATOR)
            cursor += len(PAGE_SEPARATOR)

        text = page.clean_text
        start = cursor
        end = start + len(text)
        parts.append(text)
        intervals.append(
            PageOffsetInterval(
                document_page_id=page.id,
                page_number=page.page_number,
                doc_start_char=start,
                doc_end_char=end,
            )
        )
        cursor = end

    return ("".join(parts), intervals)


def _choose_chunk_end(text: str, start: int, target_chars: int, min_chars: int, max_chars: int) -> int:
    """Find a clean chunk end preferring paragraph breaks, then sentence ends, then spaces."""
    total_len = len(text)
    if start + max_chars >= total_len:
        return total_len

    window_start = min(total_len, start + min_chars)
    window_end = min(total_len, start + max_chars)
    target_pos = min(total_len, start + target_chars)

    # 1. Paragraph break near target_pos inside [window_start, window_end]
    para_candidates = [
        m.start()
        for m in re.finditer(r"\n\n", text[window_start:window_end])
    ]
    if para_candidates:
        best_rel = min(para_candidates, key=lambda pos: abs((window_start + pos) - target_pos))
        return window_start + best_rel

    # 2. Sentence ending inside [window_start, window_end]
    sentence_candidates = [
        m.start() + 1
        for m in _SENTENCE_END_RE.finditer(text[window_start:window_end])
    ]
    if sentence_candidates:
        best_rel = min(sentence_candidates, key=lambda pos: abs((window_start + pos) - target_pos))
        return window_start + best_rel

    # 3. Single newline or whitespace boundary before window_end
    for sep in ("\n", " "):
        idx = text.rfind(sep, window_start, window_end)
        if idx > start:
            return idx

    # 4. Fallback hard cut at window_end
    return window_end


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Adjust [start, end) inward to skip leading/trailing whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end)


def _snap_overlap_start(text: str, candidate_start: int, prev_start: int, prev_end: int) -> int:
    """Advance overlap start to a clean word boundary while guaranteeing forward progress."""
    if candidate_start <= prev_start:
        return min(prev_end, prev_start + max(1, (prev_end - prev_start) // 2))

    if candidate_start >= prev_end:
        return prev_end

    # If landing mid-word, move forward to next whitespace so words aren't cut in half
    if candidate_start > 0 and not text[candidate_start - 1].isspace() and not text[candidate_start].isspace():
        next_ws = re.search(r"\s+", text[candidate_start:prev_end])
        if next_ws is not None:
            snapped = candidate_start + next_ws.end()
            if prev_start < snapped < prev_end:
                return snapped

    return candidate_start


def chunk_document_pages(
    pages: list[DocumentPage],
    *,
    target_chars: int = TARGET_CHUNK_CHARS,
    min_chars: int = MIN_CHUNK_CHARS,
    max_chars: int = MAX_CHUNK_CHARS,
    overlap_chars: int = OVERLAP_CHARS,
) -> list[ChunkedPassage]:
    """Split extracted document pages into overlapping chunks with exact page spans."""
    doc_text, intervals = _build_document_stream(pages)
    if not doc_text:
        return []

    total_len = len(doc_text)
    chunks: list[ChunkedPassage] = []
    cursor = 0
    chunk_index = 0

    while cursor < total_len:
        raw_end = _choose_chunk_end(doc_text, cursor, target_chars, min_chars, max_chars)
        start, end = _trim_span(doc_text, cursor, raw_end)

        if end > start:
            content = doc_text[start:end]
            content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

            page_spans: list[PageSpanSlice] = []
            for interval in intervals:
                if interval.doc_end_char <= start:
                    continue
                if interval.doc_start_char >= end:
                    break

                ov_start = max(start, interval.doc_start_char)
                ov_end = min(end, interval.doc_end_char)
                if ov_end > ov_start:
                    page_spans.append(
                        PageSpanSlice(
                            document_page_id=interval.document_page_id,
                            page_number=interval.page_number,
                            passage_start_char=ov_start - start,
                            passage_end_char=ov_end - start,
                            page_start_char=ov_start - interval.doc_start_char,
                            page_end_char=ov_end - interval.doc_start_char,
                        )
                    )

            chunks.append(
                ChunkedPassage(
                    chunk_index=chunk_index,
                    content=content,
                    content_hash=content_hash,
                    start_char=start,
                    end_char=end,
                    page_spans=page_spans,
                )
            )
            chunk_index += 1

        if raw_end >= total_len:
            break

        next_candidate = max(0, end - overlap_chars)
        cursor = _snap_overlap_start(doc_text, next_candidate, start if end > start else cursor, raw_end)
        while cursor < total_len and doc_text[cursor].isspace():
            cursor += 1

    return chunks
