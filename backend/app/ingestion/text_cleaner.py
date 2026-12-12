"""Deterministic whitespace normalization preserving legal text and paragraph structure."""

import re
import unicodedata

_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_page_text(raw_text: str) -> str:
    """Normalize extracted PDF page text without removing legal citations or entities.

    Operations:
    - Unicode NFKC normalization (fixes ligatures and compatibility glyphs)
    - Normalize CRLF/CR line endings to LF
    - Replace non-breaking spaces with regular ASCII spaces
    - Collapse repeated horizontal whitespace on each line while preserving newlines
    - Collapse 3+ consecutive newlines to 2 newlines (keeping paragraph breaks)
    """
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()
