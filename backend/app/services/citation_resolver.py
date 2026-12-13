"""Corpus-local deterministic citation resolution against PostgreSQL document metadata."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from app.db.models.document import Document
from app.db.models.document_metadata import DocumentMetadata
from app.services.citation_extractor import ExtractedCitationCandidate

_CASE_TITLE_PREFIX_STRIP_RE = re.compile(r"^[A-Za-z0-9./()\-\s]+?\bof\s+", re.IGNORECASE)
_VS_SPLIT_RE = re.compile(r"\s+(?:vs?\.?|versus)\s+", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")

# Generic corporate/procedural tokens ignored when computing core party-name identity
_NOISE_PARTY_TOKENS = frozenset(
    {
        "ltd",
        "limited",
        "pvt",
        "private",
        "llp",
        "co",
        "corp",
        "corpn",
        "corporation",
        "company",
        "inc",
        "ors",
        "anr",
        "another",
        "others",
        "ms",
        "rep",
        "by",
        "its",
        "authorized",
        "authorised",
        "signatory",
        "through",
        "mr",
        "mrs",
        "shri",
        "smt",
        "dr",
        "the",
        "of",
        "and",
        "in",
        "for",
        "with",
        "jv",
        "joint",
        "venture",
    }
)


@dataclass(frozen=True)
class ResolutionResult:
    """Outcome of corpus-local resolution for one extracted citation candidate."""

    target_document_id: uuid.UUID | None
    resolution_status: str  # "resolved" | "unresolved"
    resolution_method: str | None
    confidence: float


@dataclass
class _IndexedCorpusDoc:
    document_id: uuid.UUID
    year: int | None
    court_lower: str
    case_number_key: str | None
    party_left_tokens: frozenset[str]
    party_right_tokens: frozenset[str]
    neutral_ids: frozenset[str]
    reporter_ids: frozenset[str]


def normalize_case_number_key(case_number: str | None) -> str | None:
    """Normalize a court case number strictly (keeping type prefix + number + year)."""
    if not case_number or not case_number.strip():
        return None
    cleaned = re.sub(r"\s+", "", case_number).lower()
    cleaned = cleaned.replace(".", "").replace("-", "").replace("_", "")
    # Expect at least letters and digits + slash/year structure
    if not re.search(r"[a-z]+.*\d+/\d{4}", cleaned):
        return None
    return cleaned


def _party_core_tokens(party: str) -> frozenset[str]:
    lowered = party.lower().replace("m/s", " ").replace("&", " ")
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    tokens = [
        tok
        for tok in cleaned.split()
        if tok and tok not in _NOISE_PARTY_TOKENS and len(tok) >= 2
    ]
    return frozenset(tokens)


def _split_document_parties(doc: Document, meta: DocumentMetadata | None) -> tuple[frozenset[str], frozenset[str]]:
    # Prefer structured petitioners/respondents when populated
    if meta and meta.petitioners and meta.respondents:
        left = _party_core_tokens(" ".join(meta.petitioners))
        right = _party_core_tokens(" ".join(meta.respondents))
        if left and right:
            return (left, right)

    raw_title = (doc.case_title or "").strip()
    if not raw_title:
        return (frozenset(), frozenset())

    # Parquet-seeded case_title often has "<case_number> of <Petitioner> Vs <Respondent>"
    stripped = _CASE_TITLE_PREFIX_STRIP_RE.sub("", raw_title, count=1).strip()
    parts = _VS_SPLIT_RE.split(stripped, maxsplit=1)
    if len(parts) != 2:
        parts = _VS_SPLIT_RE.split(raw_title, maxsplit=1)
    if len(parts) != 2:
        return (frozenset(), frozenset())

    return (_party_core_tokens(parts[0]), _party_core_tokens(parts[1]))


def _split_cited_parties(case_title: str | None) -> tuple[frozenset[str], frozenset[str]]:
    if not case_title:
        return (frozenset(), frozenset())
    parts = _VS_SPLIT_RE.split(case_title.strip(), maxsplit=1)
    if len(parts) != 2:
        return (frozenset(), frozenset())
    return (_party_core_tokens(parts[0]), _party_core_tokens(parts[1]))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _extract_doc_known_identifiers(
    doc: Document,
    meta: DocumentMetadata | None,
) -> tuple[frozenset[str], frozenset[str]]:
    neutrals: set[str] = set()
    reporters: set[str] = set()

    if meta:
        for cit in meta.case_citations_mentioned or []:
            norm = " ".join(str(cit).split()).strip()
            if re.match(r"^(?:19|20)\d{2}:[A-Z]{2,6}:\d+(?:-(?:DB|FB|SB))?$", norm, re.I) or re.match(
                r"^(?:19|20)\d{2}\s+INSC\s+\d+$", norm
            ):
                neutrals.add(norm.upper())
            elif norm:
                reporters.add(norm.lower())

        prov = meta.field_provenance_json or {}
        for key in ("neutral_citation", "neutral_citations", "citation", "reporter_citation"):
            val = prov.get(key)
            if isinstance(val, str) and val.strip():
                v = " ".join(val.split()).strip()
                if ":" in v or "INSC" in v:
                    neutrals.add(v.upper())
                else:
                    reporters.add(v.lower())
            elif isinstance(val, list):
                for item in val:
                    v = " ".join(str(item).split()).strip()
                    if v:
                        neutrals.add(v.upper())

    return (frozenset(neutrals), frozenset(reporters))


class CorpusCitationResolver:
    """Resolves normalized citations strictly against judgments stored in the corpus."""

    def __init__(
        self,
        documents: list[Document],
        metadata_by_doc: dict[uuid.UUID, DocumentMetadata] | None = None,
    ) -> None:
        meta_map = metadata_by_doc or {}
        self._docs: list[_IndexedCorpusDoc] = []
        self._by_neutral: dict[str, list[uuid.UUID]] = {}
        self._by_reporter: dict[str, list[uuid.UUID]] = {}
        self._by_case_number: dict[str, list[uuid.UUID]] = {}

        for doc in documents:
            meta = meta_map.get(doc.id)
            left, right = _split_document_parties(doc, meta)
            case_num_key = normalize_case_number_key(doc.case_number)
            neutrals, reporters = _extract_doc_known_identifiers(doc, meta)

            indexed = _IndexedCorpusDoc(
                document_id=doc.id,
                year=doc.year,
                court_lower=(doc.court_name or "").strip().lower(),
                case_number_key=case_num_key,
                party_left_tokens=left,
                party_right_tokens=right,
                neutral_ids=neutrals,
                reporter_ids=reporters,
            )
            self._docs.append(indexed)

            for nid in neutrals:
                self._by_neutral.setdefault(nid, []).append(doc.id)
            for rid in reporters:
                self._by_reporter.setdefault(rid, []).append(doc.id)
            if case_num_key:
                self._by_case_number.setdefault(case_num_key, []).append(doc.id)

    def resolve(
        self,
        *,
        source_document_id: uuid.UUID,
        candidate: ExtractedCitationCandidate,
    ) -> ResolutionResult:
        """Resolve one extracted citation strictly against corpus documents (no guessing)."""
        norm = candidate.normalized_citation.strip()
        base_conf = candidate.confidence

        # 1. Exact neutral citation match
        if candidate.citation_type in ("neutral_hc", "neutral_sc"):
            targets = [
                tid
                for tid in self._by_neutral.get(norm.upper(), [])
                if tid != source_document_id
            ]
            if len(targets) == 1:
                return ResolutionResult(
                    target_document_id=targets[0],
                    resolution_status="resolved",
                    resolution_method="neutral_citation",
                    confidence=0.99,
                )

        # 2. Exact stored reporter identifier match (never matches across unrelated self/multi docs)
        if candidate.citation_type not in ("case_title_only",):
            targets = [
                tid
                for tid in self._by_reporter.get(norm.lower(), [])
                if tid != source_document_id
            ]
            if len(targets) == 1:
                return ResolutionResult(
                    target_document_id=targets[0],
                    resolution_status="resolved",
                    resolution_method="reporter_citation",
                    confidence=0.98,
                )

        # 3. Exact normalized case_number match (must include type prefix + num/year)
        case_key = normalize_case_number_key(candidate.original_text)
        if case_key:
            targets = [
                tid
                for tid in self._by_case_number.get(case_key, [])
                if tid != source_document_id
            ]
            if len(targets) == 1:
                return ResolutionResult(
                    target_document_id=targets[0],
                    resolution_status="resolved",
                    resolution_method="case_number",
                    confidence=0.95,
                )

        # 4. Strict two-party case-title match (+ year consistency guard when year is known)
        cited_left, cited_right = _split_cited_parties(candidate.cited_case_title)
        if len(cited_left) >= 1 and len(cited_right) >= 1:
            year_match = _YEAR_RE.search(norm)
            cited_year = int(year_match.group(1)) if year_match else None

            matched_ids: list[uuid.UUID] = []
            for doc in self._docs:
                if doc.document_id == source_document_id:
                    continue
                if not doc.party_left_tokens or not doc.party_right_tokens:
                    continue
                if cited_year is not None and doc.year is not None and doc.year != cited_year:
                    continue

                sim_left = _jaccard(cited_left, doc.party_left_tokens)
                sim_right = _jaccard(cited_right, doc.party_right_tokens)
                if sim_left >= 0.85 and sim_right >= 0.85:
                    matched_ids.append(doc.document_id)

            if len(matched_ids) == 1:
                return ResolutionResult(
                    target_document_id=matched_ids[0],
                    resolution_status="resolved",
                    resolution_method="exact_case_title",
                    confidence=round(min(0.92, base_conf), 2),
                )

        return ResolutionResult(
            target_document_id=None,
            resolution_status="unresolved",
            resolution_method=None,
            confidence=base_conf,
        )
