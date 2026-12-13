"""Deterministic Indian legal case-law citation extractor and normalizer."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.db.models.passage import Passage

EXTRACTION_METHOD = "deterministic_parser_v1"

# Standard Indian reporter court casing lookup
_COURT_CASE_MAP: dict[str, str] = {
    "sc": "SC",
    "scw": "SCW",
    "noc": "NOC",
    "del": "Del",
    "dhc": "Del",
    "bom": "Bom",
    "cal": "Cal",
    "mad": "Mad",
    "mhc": "Mad",
    "all": "All",
    "kar": "Kar",
    "ker": "Ker",
    "guj": "Guj",
    "ap": "AP",
    "pat": "Pat",
    "raj": "Raj",
    "mp": "MP",
    "ori": "Ori",
    "jhar": "Jhar",
    "chh": "Chh",
    "utt": "Utt",
    "hp": "HP",
    "j&k": "J&K",
    "p&h": "P&H",
    "gau": "Gau",
    "tel": "Tel",
    "ts": "TS",
}

_STATUTE_GUARD_RE = re.compile(
    r"^(?:section|sec\.?|article|art\.?|order|rule|clause|sub-?section|schedule|"
    r"explanation|proviso|chapter|part|act|code|constitution|rules|regulations)\b",
    re.IGNORECASE,
)

# Suffix/noise words inside Indian party names to distinguish genuine case titles from prose
_PARTY_ENTITY_CUE_RE = re.compile(
    r"\b(?:ltd\.?|limited|pvt\.?|private|llp|corp\.?|corpn\.?|corporation|company|co\.|"
    r"inc\.?|union\s+of\s+india|state\s+of\s+[a-z]+|bank|authority|nhai|dmrc|railways?|"
    r"enterprise[s]?|infra(?:structure)?|power|engineer(?:s|ing)?|developers?|"
    r"financial|finance|industries|projects?|ventures?|builders?|piles|steel|"
    r"electric(?:al)?|technologies|collieries|petroleum|associates|traders|"
    r"holdings?|logistics|ports?|hospital|university|board|commission|tribunal|"
    r"cit|commissioner|assignee|ors\.?|anr\.?|m/s)\b",
    re.IGNORECASE,
)

_CASE_TITLE_PREFIX_RE = re.compile(
    r"(?:^|[\n\[;(,:]|\.\s*(?:\d{1,2}\s+)?|\b(?:in|see|relying\s+on|relied\s+(?:on|upon)|followed\s+in|"
    r"judgment\s+(?:in|of)|case\s+of|held\s+in|citing|cited\s+in|vide)\s+)"
    r"([A-Z][A-Za-z0-9&'\-()/\s,.]{1,75}?\s+(?:vs?\.|Vs?\.|versus)\s+[A-Z][A-Za-z0-9.&'\-()/\s]{1,75}?)"
    r"(?=(?:\d*\s*[,\[(]|\d+\b|\s*$|\s+(?:wherein|where|held|observed|summarises|summarizes|has|had|was|is|inter\s+alia|adverting|relying|referring)\b))",
    re.MULTILINE,
)

# Matches explicit precedent case-title immediately before a reporter hit (avoids bleeding past delimiters)
_PRECEDING_TITLE_RE = re.compile(
    r"(?:^|[\n;\[\]]|\.\s*(?:\d{1,2}\s+)?|,\s+(?:and\s+)?|\band\s+|\bin\s+)"
    r"([A-Z][A-Za-z0-9.&'\-() ]{1,80}?\s+(?:vs?\.|Vs?\.|versus)\s+[A-Z][A-Za-z0-9.&'\-() ]{1,80}?)"
    r"\s*(?:,|\[|\()\s*$"
)


@dataclass(frozen=True)
class ExtractedCitationCandidate:
    """Deterministic citation extraction result anchored to passage and page spans."""

    original_text: str
    normalized_citation: str
    citation_type: str
    cited_case_title: str | None
    source_passage_id: int
    source_page_numbers: list[int]
    context_excerpt: str
    local_char_start: int
    local_char_end: int
    global_char_start: int
    confidence: float


def _canon_court(token: str) -> str:
    cleaned = token.strip().rstrip(".")
    return _COURT_CASE_MAP.get(cleaned.lower(), cleaned)


def _collapse_ws(text: str) -> str:
    return " ".join(text.split()).strip()


def _clean_case_title(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = _collapse_ws(raw)
    # Strip sentence-bleed before numbered paragraph markers e.g. "SCC 433. 21. In ..."
    cleaned = re.sub(r"^.*?\b\d{1,3}\.\s+(?:in\s+)?", "", cleaned, flags=re.IGNORECASE)
    # Strip any prose preamble ending in " in <Capitalized Party>" or " case of <Capitalized Party>"
    preamble_match = re.match(
        r"^(?i:.*?\b(?:in|case\s+of|judgment\s+of|judgement\s+of|decision\s+of|view\s+in))\s+([A-Z].+\s+(?i:vs?\.?|versus)\s+.+)$",
        cleaned,
    )
    if preamble_match:
        cleaned = preamble_match.group(1)
    cleaned = re.sub(
        r"^(?:recently,?\s+|similar(?:ly)?,?\s+|vide\s+|see\s+|in\s+)+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = cleaned.strip(" ,;:[(").rstrip(".,;:")
    cleaned = re.sub(r"\s+(?:and|&)$", "", cleaned, flags=re.IGNORECASE).strip()
    # Drop trailing footnote markers e.g. "Ltd.15" or "Ltd. 6"
    cleaned = re.sub(r"(?<=[A-Za-z.)])\s*\d{1,2}$", "", cleaned).strip()
    if len(cleaned) < 6 or not re.search(r"\s+(?:vs?\.?|versus)\s+", cleaned, re.IGNORECASE):
        return None
    if _STATUTE_GUARD_RE.match(cleaned):
        return None
    # Reject cover-page cause-title or advocate-appearance artifacts
    if ".." in cleaned or re.search(r"\b(?:advocates?|counsel|advs?\.?(?=\s|,|$))", cleaned, re.IGNORECASE):
        return None
    # Split around first v. / vs. / versus and validate both sides
    parts = re.split(r"\s+(?:vs?\.?|versus)\s+", cleaned, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return None
    left, right = parts[0].strip(), parts[1].strip()
    if len(left) < 2 or len(right) < 2:
        return None
    if re.search(r"\b(?:applicant|petitioner|appellant|plaintiff|respondent|defendant)s?$", left, re.I):
        return None
    if re.fullmatch(r"(?:ltd\.?|limited|pvt\.?|private|company|co\.?|m/s|\(?p\)?\s*ltd\.?)", left, re.I):
        return None
    if re.fullmatch(r"(?:m/s|the|and|general|limited)", right, re.I):
        return None
    if re.search(r"\b(?:Arbitration and Conciliation Act|Constitution of India|Contract Act)\b", cleaned, re.I):
        return None
    return cleaned


def normalize_case_title_key(title: str) -> str:
    """Create canonical lowercase key for case-title normalization."""
    normalized = _collapse_ws(title)
    normalized = re.sub(r"\s+(?:vs?\.?|versus)\s+", " v. ", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"[,;]+", "", normalized)
    return normalized.lower()


def _extract_preceding_title(text: str, match_start: int) -> tuple[str | None, int | None]:
    window_start = max(0, match_start - 160)
    window = text[window_start:match_start]
    # Replace newlines with spaces so wrapped party names remain intact
    window_flat = re.sub(r"\s*\n\s*", " ", window)
    m = _PRECEDING_TITLE_RE.search(window_flat)
    if not m:
        return (None, None)
    candidate = _clean_case_title(m.group(1))
    if not candidate:
        return (None, None)
    # Require either entity cue or multiple proper words to avoid prose false positives
    if not _PARTY_ENTITY_CUE_RE.search(candidate) and len(candidate.split()) < 4:
        return (None, None)
    approx_start = max(window_start, match_start - (len(window_flat) - m.start(1)) - 4)
    return (candidate, approx_start)


def _extract_context_excerpt(text: str, start: int, end: int, radius: int = 120) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    snippet = _collapse_ws(text[left:right])
    if left > 0:
        snippet = "..." + snippet
    if right < len(text):
        snippet = snippet + "..."
    return snippet


def resolve_pages_for_span(passage: Passage, local_start: int, local_end: int) -> list[int]:
    """Map passage character offsets strictly to authoritative 1-based physical PDF pages."""
    pages: set[int] = set()
    for span in passage.page_spans:
        # Check interval overlap between [local_start, local_end) and [span.passage_start_char, span.passage_end_char)
        if local_end > span.passage_start_char and local_start < span.passage_end_char:
            pages.add(span.document_page.page_number)
    if not pages and passage.page_spans:
        pages = {span.document_page.page_number for span in passage.page_spans}
    return sorted(pages)


# Matches Supreme Court Civil Appeal / SLP or explicit precedent-cued HC case numbers
_SC_APPEAL_RE = re.compile(
    r"\b(Civil\s+Appeal\s+Nos?\.?\s*\d+(?:\s*[-–]\s*\d+)?\s+of\s+(?:19|20)\d{2}|"
    r"S\.?L\.?P\.?\s*\((?:C|Crl\.?)\)\s*Nos?\.?\s*\d+\s+of\s+(?:19|20)\d{2})\b",
    re.IGNORECASE,
)

_CUED_HC_CASE_RE = re.compile(
    r"(?:\b(?:judgment|order|decision|ruling)\s+(?:dated\s+\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\s+)?in\s+)"
    r"((?:O\.?M\.?P\.?(?:\s*\([^)]+\))*|ARB\.?\s*A\.?(?:\s*\([^)]+\))*|ARB\.?\s*P\.?|Arb\.?\s*O\.?P\.?(?:\s*\([^)]+\))?|"
    r"CS\s*\(COMM\.?\)|W\.?P\.?\s*\([A-Z.]+\)|F\.?A\.?O\.?(?:\s*\([A-Z.]+\))*|"
    r"L\.?P\.?A\.?|O\.?S\.?A\.?)(?:[\s/]+(?:Nos?\.?[\s/]*)?|[\s/]*)\d+\s*(?:/|\s+of\s+)\s*(?:19|20)\d{2})\b",
    re.IGNORECASE,
)


def _normalize_case_number_citation(raw: str) -> str:
    return _collapse_ws(raw).replace(" / ", "/")


# Ordered list of (citation_type, confidence, compiled_regex, normalizer_fn)
_REPORTER_PATTERNS: list[tuple[str, float, re.Pattern[str], object]] = [
    # 1. Neutral High Court citations e.g. 2024:DHC:1234, 2024:DHC:1234-DB, 2025:MHC:45
    (
        "neutral_hc",
        0.97,
        re.compile(r"\b((?:19|20)\d{2})\s*:\s*([A-Z]{2,6})\s*:\s*(\d+)(?:\s*-\s*(DB|FB|SB))?\b"),
        lambda m: f"{m.group(1)}:{m.group(2).upper()}:{m.group(3)}"
        + (f"-{m.group(4).upper()}" if m.group(4) else ""),
    ),
    # 2. Supreme Court Neutral Citation (INSC)
    (
        "neutral_sc",
        0.97,
        re.compile(r"\b((?:19|20)\d{2})\s+INSC\s+(\d+)\b"),
        lambda m: f"{m.group(1)} INSC {m.group(2)}",
    ),
    # 3. SCC OnLine e.g. "2019 SCC OnLine SC 1638", "(2021) SCC Online Cal 1601"
    (
        "scc_online",
        0.96,
        re.compile(
            r"(?:\(((?:19|20)\d{2})\)|\b((?:19|20)\d{2}))\s+SCC\s+OnLine\s+([A-Za-z][A-Za-z.&]{1,10})\s+(\d+)\b",
            re.IGNORECASE,
        ),
        lambda m: f"{m.group(1) or m.group(2)} SCC OnLine {_canon_court(m.group(3))} {m.group(4)}",
    ),
    # 4. Supplementary SCC e.g. "1990 Supp SCC 727", "1994 Supp (1) SCC 644"
    (
        "scc_supp",
        0.96,
        re.compile(
            r"(?:\(((?:19|20)\d{2})\)|\b((?:19|20)\d{2}))\s+Supp\.?(?:\s*\((\d+)\))?\s+SCC\s+\(?(\d+)\)?\b",
            re.IGNORECASE,
        ),
        lambda m: (
            f"{m.group(1) or m.group(2)} Supp ({m.group(3)}) SCC {m.group(4)}"
            if m.group(3)
            else f"{m.group(1) or m.group(2)} Supp SCC {m.group(4)}"
        ),
    ),
    # 5. Standard SCC e.g. "(2017) 1 SCC 487", "(2010) (4) SCC (518)"
    (
        "scc",
        0.96,
        re.compile(
            r"\(((?:19|20)\d{2})\)\s*\(?(\d{1,2})\)?\s+SCC(?!\s*OnLine)\s+\(?(\d+)\)?",
            re.IGNORECASE,
        ),
        lambda m: f"({m.group(1)}) {m.group(2)} SCC {m.group(3)}",
    ),
    # 6. AIR e.g. "AIR 2019 SC 5041", "AIR 1959 SC 689"
    (
        "air",
        0.95,
        re.compile(
            r"\bAIR\s+((?:19|20)\d{2})\s+(SC|Del|Bom|Cal|Mad|All|Kar|Ker|Guj|P&H|AP|Pat|Raj|MP|Ori|Jhar|Chh|Utt|HP|J&K|Gau|SCW|NOC)\s+(\d+)\b",
            re.IGNORECASE,
        ),
        lambda m: f"AIR {m.group(1)} {_canon_court(m.group(2))} {m.group(3)}",
    ),
    # 7. SCR e.g. "[2023] 4 S.C.R. 120" or "(1962) 2 SCR 10"
    (
        "scr",
        0.94,
        re.compile(
            r"(?:\[((?:19|20)\d{2})\]|\(((?:19|20)\d{2})\))\s*(?:(\d{1,2})\s+)?S\.?C\.?R\.?\s+(\d+)\b",
            re.IGNORECASE,
        ),
        lambda m: (
            f"[{m.group(1) or m.group(2)}] {m.group(3)} SCR {m.group(4)}"
            if m.group(3)
            else f"[{m.group(1) or m.group(2)}] SCR {m.group(4)}"
        ),
    ),
    # 8. LiveLaw e.g. "2023 LiveLaw (SC) 417"
    (
        "livelaw",
        0.92,
        re.compile(
            r"(?:\[((?:19|20)\d{2})\]|\(((?:19|20)\d{2})\)|\b((?:19|20)\d{2}))\s+LiveLaw\s*\(([A-Za-z]{2,8})\)\s*(\d+)\b",
            re.IGNORECASE,
        ),
        lambda m: f"{m.group(1) or m.group(2) or m.group(3)} LiveLaw ({_canon_court(m.group(4))}) {m.group(5)}",
    ),
    # 9. High Court Cases e.g. "(2021) 4 HCC (Del) 642"
    (
        "hcc",
        0.92,
        re.compile(
            r"\(((?:19|20)\d{2})\)\s*(\d{1,2})\s+HCC\s*\(([A-Za-z]{2,8})\)\s*(\d+)\b",
            re.IGNORECASE,
        ),
        lambda m: f"({m.group(1)}) {m.group(2)} HCC ({_canon_court(m.group(3))}) {m.group(4)}",
    ),
    # 10. Indian Law Reports e.g. "ILR 1948 Bom 1", "ILR (2015) 2 Del 104"
    (
        "ilr",
        0.90,
        re.compile(
            r"\bILR\s+(?:\(((?:19|20)\d{2})\)\s*(\d{1,2})|((?:19|20)\d{2}))\s+([A-Za-z]{2,8})\s+(\d+)\b",
            re.IGNORECASE,
        ),
        lambda m: (
            f"ILR ({m.group(1)}) {m.group(2)} {_canon_court(m.group(4))} {m.group(5)}"
            if m.group(1)
            else f"ILR {m.group(3)} {_canon_court(m.group(4))} {m.group(5)}"
        ),
    ),
    # 11. Regional / Indian HC & SC reporters: DLT, DRJ, Arb LR, MLJ, CTC, LW, SCALE
    (
        "hc_reporter",
        0.88,
        re.compile(
            r"(?:\(((?:19|20)\d{2})\)|\[((?:19|20)\d{2})\])\s*(\d{1,2})\s+(DLT|DRJ|MLJ|CTC|LW|SCALE|Arb\.?\s*L\.?R\.?)\s+(\d+)\b",
            re.IGNORECASE,
        ),
        lambda m: f"({m.group(1) or m.group(2)}) {m.group(3)} {_collapse_ws(m.group(4)).upper() if m.group(4).upper() in {'DLT', 'DRJ', 'MLJ', 'CTC', 'LW', 'SCALE'} else 'Arb LR'} {m.group(5)}",
    ),
    # 12. DLT volume-first format: "250 (2018) DLT 100"
    (
        "hc_reporter",
        0.88,
        re.compile(r"\b(\d{1,3})\s*\(((?:19|20)\d{2})\)\s*DLT\s+(\d+)\b", re.IGNORECASE),
        lambda m: f"{m.group(1)} ({m.group(2)}) DLT {m.group(3)}",
    ),
    # 13. MANU reporter e.g. "MANU/SC/0123/2020" or "MANU/DE/1234/2023"
    (
        "manu",
        0.93,
        re.compile(r"\bMANU/([A-Z]{2,4})/(\d{4})/(\d{4})\b"),
        lambda m: f"MANU/{m.group(1).upper()}/{m.group(2)}/{m.group(3)}",
    ),
]


def _overlaps(span: tuple[int, int], occupied: list[tuple[int, int]]) -> bool:
    s, e = span
    return any(e > os and s < oe for os, oe in occupied)


def _is_own_case_header(text: str, start: int, end: int) -> bool:
    """Reject cause-title party blocks on cover pages (e.g. PETITIONER vs RESPONDENT)."""
    after = text[end : min(len(text), end + 120)]
    before = text[max(0, start - 120) : start]
    if re.search(r"\b(?:versus|petitioner|respondent|appellant|plaintiff|defendant)\b", after, re.I):
        return True
    if re.search(r"\b(?:coram|hon'ble|between|in the matter of|neutral citation)\b", before, re.I):
        return True
    return False


def extract_citations_from_passage(passage: Passage) -> list[ExtractedCitationCandidate]:
    """Extract normalized case-law citation candidates from one stored passage."""
    text = passage.content
    if not text or not text.strip():
        return []

    occupied_spans: list[tuple[int, int]] = []
    candidates: list[ExtractedCitationCandidate] = []

    for ctype, confidence, pattern, normalizer in _REPORTER_PATTERNS:
        for match in pattern.finditer(text):
            span = (match.start(), match.end())
            if _overlaps(span, occupied_spans):
                continue

            original_text = match.group(0).strip()
            normalized = normalizer(match)  # type: ignore[operator]
            cited_title, title_start = _extract_preceding_title(text, match.start())
            if title_start is not None:
                occupied_spans.append((title_start, match.end()))
            else:
                occupied_spans.append(span)

            pages = resolve_pages_for_span(passage, match.start(), match.end())
            ctx_start = title_start if title_start is not None else match.start()
            context = _extract_context_excerpt(text, ctx_start, match.end())

            candidates.append(
                ExtractedCitationCandidate(
                    original_text=original_text,
                    normalized_citation=normalized,
                    citation_type=ctype,
                    cited_case_title=cited_title,
                    source_passage_id=passage.id,
                    source_page_numbers=pages,
                    context_excerpt=context,
                    local_char_start=match.start(),
                    local_char_end=match.end(),
                    global_char_start=passage.start_char + match.start(),
                    confidence=confidence,
                )
            )

    # Extract standalone "Party A v. Party B" case citations not accompanied by a matched reporter
    for match in _CASE_TITLE_PREFIX_RE.finditer(text):
        span = (match.start(1), match.end(1))
        if _overlaps(span, occupied_spans):
            continue
        cleaned_title = _clean_case_title(match.group(1))
        if not cleaned_title:
            continue
        if _is_own_case_header(text, span[0], span[1]):
            continue
        # Require explicit legal-entity cue or judicial attribution context
        context_before = text[max(0, span[0] - 50) : span[0]]
        has_context_cue = bool(
            re.search(
                r"\b(?:in|case\s+of|judgment\s+(?:of|in)|relied\s+(?:on|upon)|followed\s+in|"
                r"held\s+in|law\s+laid\s+down|supra|apex\s+court|supreme\s+court|high\s+court)\b",
                context_before,
                re.IGNORECASE,
            )
        )
        if not _PARTY_ENTITY_CUE_RE.search(cleaned_title) and not has_context_cue:
            continue
        # Procedural "Petitioners v. Respondents" or SCC bracketed echo "[Same Title, reporter]" guard
        if re.fullmatch(
            r"(?:petitioners?|appellants?|plaintiffs?)\s+(?:vs?\.?|versus)\s+(?:respondents?|defendants?)",
            cleaned_title,
            re.IGNORECASE,
        ):
            continue
        trailing_bracket = _collapse_ws(text[span[1] : min(len(text), span[1] + 90)])
        if trailing_bracket.startswith("[") and normalize_case_title_key(cleaned_title)[:25] in normalize_case_title_key(trailing_bracket):
            continue

        occupied_spans.append(span)
        pages = resolve_pages_for_span(passage, span[0], span[1])
        candidates.append(
            ExtractedCitationCandidate(
                original_text=_collapse_ws(match.group(1)),
                normalized_citation=f"title:{normalize_case_title_key(cleaned_title)}",
                citation_type="case_title_only",
                cited_case_title=cleaned_title,
                source_passage_id=passage.id,
                source_page_numbers=pages,
                context_excerpt=_extract_context_excerpt(text, span[0], span[1]),
                local_char_start=span[0],
                local_char_end=span[1],
                global_char_start=passage.start_char + span[0],
                confidence=0.65,
            )
        )

    # Extract contextual Supreme Court appeal / SLP or judgment-cued HC case-number citations
    for pattern in (_SC_APPEAL_RE, _CUED_HC_CASE_RE):
        for match in pattern.finditer(text):
            group_idx = 1 if pattern is _CUED_HC_CASE_RE else 1
            span = (match.start(group_idx), match.end(group_idx))
            if _overlaps(span, occupied_spans):
                continue
            original_text = match.group(group_idx).strip()
            cited_title, title_start = _extract_preceding_title(text, match.start())
            occupied_spans.append((title_start, span[1]) if title_start is not None else span)
            pages = resolve_pages_for_span(passage, span[0], span[1])
            ctx_start = title_start if title_start is not None else span[0]
            candidates.append(
                ExtractedCitationCandidate(
                    original_text=original_text,
                    normalized_citation=_normalize_case_number_citation(original_text),
                    citation_type="case_number",
                    cited_case_title=cited_title,
                    source_passage_id=passage.id,
                    source_page_numbers=pages,
                    context_excerpt=_extract_context_excerpt(text, ctx_start, span[1]),
                    local_char_start=span[0],
                    local_char_end=span[1],
                    global_char_start=passage.start_char + span[0],
                    confidence=0.82,
                )
            )

    candidates.sort(key=lambda c: c.local_char_start)
    return candidates


def extract_citations_for_document(passages: list[Passage]) -> list[ExtractedCitationCandidate]:
    """Extract and deduplicate occurrences across overlapping passages of a document."""
    ordered = sorted(passages, key=lambda p: p.chunk_index)
    deduped: list[ExtractedCitationCandidate] = []
    seen_keys: set[tuple[str, int]] = set()
    seen_fuzzy_positions: list[tuple[str, int]] = []

    for passage in ordered:
        for cand in extract_citations_from_passage(passage):
            exact_key = (cand.normalized_citation, cand.global_char_start)
            if exact_key in seen_keys:
                continue
            # Also handle tiny offset shifts (<= 15 chars) across chunk boundaries
            if any(
                norm == cand.normalized_citation and abs(pos - cand.global_char_start) <= 15
                for norm, pos in seen_fuzzy_positions
            ):
                continue
            seen_keys.add(exact_key)
            seen_fuzzy_positions.append((cand.normalized_citation, cand.global_char_start))
            deduped.append(cand)

    return deduped
