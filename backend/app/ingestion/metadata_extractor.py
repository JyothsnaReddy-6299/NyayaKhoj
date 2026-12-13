"""Deterministic, provenance-preserving legal metadata extraction from judgment PDFs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Sequence

from app.db.models.document import Document
from app.db.models.document_metadata import DocumentMetadata
from app.db.models.document_page import DocumentPage
from app.db.models.enums import CommercialStatus, DocumentType
from app.db.models.extracted_citation import ExtractedCitation
from app.ingestion.manifest_loader import _parse_case_type_and_number, _split_hc_parties

EXTRACTOR_VERSION = "deterministic_rules_v1"

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

# Canonical Indian statutes ordered by specificity (matched case-insensitively)
_CANONICAL_STATUTES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\bArbitration\s+and\s+Conciliation\s+Act\s*,?\s*1996\b", re.IGNORECASE),
        "Arbitration and Conciliation Act, 1996",
    ),
    (
        re.compile(r"\bArbitration\s+Act\s*,?\s*1940\b", re.IGNORECASE),
        "Arbitration Act, 1940",
    ),
    (
        re.compile(r"\bCommercial\s+Courts\s*(?:,\s*Commercial\s+Division\s+and\s+Commercial\s+Appellate\s+Division\s+of\s+High\s+Courts\s*)?Act\s*,?\s*2015\b", re.IGNORECASE),
        "Commercial Courts Act, 2015",
    ),
    (
        re.compile(r"\bCode\s+of\s+Civil\s+Procedure\s*,?\s*1908\b|\bC\.?P\.?C\.?,?\s*1908\b", re.IGNORECASE),
        "Code of Civil Procedure, 1908",
    ),
    (
        re.compile(r"\bCode\s+of\s+Criminal\s+Procedure\s*,?\s*1973\b|\bCr\.?P\.?C\.?,?\s*1973\b", re.IGNORECASE),
        "Code of Criminal Procedure, 1973",
    ),
    (
        re.compile(r"\bIndian\s+Contract\s+Act\s*,?\s*1872\b|\bContract\s+Act\s*,?\s*1872\b", re.IGNORECASE),
        "Indian Contract Act, 1872",
    ),
    (
        re.compile(r"\bSpecific\s+Relief\s+Act\s*,?\s*1963\b", re.IGNORECASE),
        "Specific Relief Act, 1963",
    ),
    (
        re.compile(r"\bInsolvency\s+and\s+Bankruptcy\s+Code\s*,?\s*2016\b|\bIBC\s*,?\s*2016\b", re.IGNORECASE),
        "Insolvency and Bankruptcy Code, 2016",
    ),
    (
        re.compile(r"\bLimitation\s+Act\s*,?\s*1963\b", re.IGNORECASE),
        "Limitation Act, 1963",
    ),
    (
        re.compile(r"\bIndian\s+Evidence\s+Act\s*,?\s*1872\b|\bEvidence\s+Act\s*,?\s*1872\b", re.IGNORECASE),
        "Indian Evidence Act, 1872",
    ),
    (
        re.compile(r"\bTransfer\s+of\s+Property\s+Act\s*,?\s*1882\b", re.IGNORECASE),
        "Transfer of Property Act, 1882",
    ),
    (
        re.compile(r"\bNegotiable\s+Instruments\s+Act\s*,?\s*1881\b", re.IGNORECASE),
        "Negotiable Instruments Act, 1881",
    ),
    (
        re.compile(r"\bPatents\s+Act\s*,?\s*1970\b", re.IGNORECASE),
        "Patents Act, 1970",
    ),
    (
        re.compile(r"\bTrade\s+Marks\s+Act\s*,?\s*1999\b", re.IGNORECASE),
        "Trade Marks Act, 1999",
    ),
    (
        re.compile(r"\bCopyright\s+Act\s*,?\s*1957\b", re.IGNORECASE),
        "Copyright Act, 1957",
    ),
    (
        re.compile(r"\bCompanies\s+Act\s*,?\s*2013\b", re.IGNORECASE),
        "Companies Act, 2013",
    ),
    (
        re.compile(r"\bCompanies\s+Act\s*,?\s*1956\b", re.IGNORECASE),
        "Companies Act, 1956",
    ),
    (
        re.compile(r"\bMicro,?\s+Small\s+and\s+Medium\s+Enterprises\s+Development\s+Act\s*,?\s*2006\b|\bMSMED\s+Act\s*,?\s*2006\b", re.IGNORECASE),
        "Micro, Small and Medium Enterprises Development Act, 2006",
    ),
    (
        re.compile(r"\bElectricity\s+Act\s*,?\s*2003\b", re.IGNORECASE),
        "Electricity Act, 2003",
    ),
    (
        re.compile(r"\bIncome[\s\-]+Tax\s+Act\s*,?\s*1961\b", re.IGNORECASE),
        "Income-Tax Act, 1961",
    ),
    (
        re.compile(r"\bIndian\s+Penal\s+Code\s*,?\s*1860\b|\bIPC\s*,?\s*1860\b", re.IGNORECASE),
        "Indian Penal Code, 1860",
    ),
    (
        re.compile(r"\bGeneral\s+Clauses\s+Act\s*,?\s*1897\b", re.IGNORECASE),
        "General Clauses Act, 1897",
    ),
    (
        re.compile(r"\bInterest\s+Act\s*,?\s*1978\b", re.IGNORECASE),
        "Interest Act, 1978",
    ),
    (
        re.compile(r"\bIndian\s+Stamp\s+Act\s*,?\s*1899\b", re.IGNORECASE),
        "Indian Stamp Act, 1899",
    ),
    (
        re.compile(r"\bRegistration\s+Act\s*,?\s*1908\b", re.IGNORECASE),
        "Registration Act, 1908",
    ),
    (
        re.compile(r"\bSecuritisation\s+and\s+Reconstruction\s+of\s+Financial\s+Assets\s+and\s+Enforcement\s+of\s+Security\s+Interest\s+Act\s*,?\s*2002\b|\bSARFAESI\s+Act\s*,?\s*2002\b", re.IGNORECASE),
        "SARFAESI Act, 2002",
    ),
    (
        re.compile(r"\bConstitution\s+of\s+India\b", re.IGNORECASE),
        "Constitution of India",
    ),
]

# Fallback generic Indian Act pattern (captures named Acts with 4-digit year, balanced parentheses only)
_GENERIC_ACT_RE = re.compile(
    r"\b((?:[A-Z][A-Za-z.&'\-]+(?:\s*\([A-Za-z,\s.&'\-]+\))?(?:\s+(?:of|and|for|to|in|the|on|under))?\s+){1,6}"
    r"(?:Act|Code|Ordinance|Rules|Regulations))\s*,?\s*((?:18|19|20)\d{2})\b"
)
_GENERIC_ACT_STOPWORDS = frozenset({"the", "said", "impugned", "this", "that", "present", "section", "under", "earlier", "amended", "of", "and", "to", "for", "in"})

_SECTION_RE = re.compile(
    r"\b(?:"
    r"Section(?:s)?\s+\d+[A-Z]{0,2}(?:\([^)\s]{1,8}\))*(?:\s*(?:,|to|and|&|r/w|read\s+with)\s*\d+[A-Z]{0,2}(?:\([^)\s]{1,8}\))*)*"
    r"|"
    r"Article(?:s)?\s+\d+[A-Z]?(?:\([^)\s]{1,8}\))*(?:\s*(?:,|and|&)\s*\d+[A-Z]?(?:\([^)\s]{1,8}\))*)*"
    r"|"
    r"Order\s+[IVXLC\d]+\s+Rule(?:s)?\s+\d+(?:\s*(?:,|and|&|to)\s*\d+)*"
    r")(?=\s|[,.;:)]|$)",
    re.IGNORECASE,
)

# Supreme Court / High Court Case Type headers on pages 1-2
_SC_CASE_HEADER_RE = re.compile(
    r"\b("
    r"Civil\s+Appeal|Criminal\s+Appeal|Special\s+Leave\s+Petition\s*\([^)]+\)|"
    r"Arbitration\s+Petition|Writ\s+Petition\s*\([^)]+\)|Transfer\s+Petition\s*\([^)]+\)|"
    r"Review\s+Petition\s*\([^)]+\)|Contempt\s+Petition\s*\([^)]+\)|"
    r"Miscellaneous\s+Application|Original\s+Suit"
    r")\s+(?:No\.?|Nos\.?)\s*([0-9A-Za-z\-/&\s]+?\s+of\s+\d{4})\b",
    re.IGNORECASE,
)

_HC_CASE_HEADER_RE = re.compile(
    r"\b("
    r"ARB\.?\s*A\.?\s*\(COMM\.?\)|ARB\.?\s*P\.?|O\.M\.P\.?\s*\(COMM\.?\)|"
    r"O\.M\.P\.?\s*\([^)]+\)|CS\s*\(COMM\)|FAO\s*\(OS\)\s*\(COMM\)|"
    r"W\.P\.?\s*\(C\)|C\.M\.A\.?|Arb\.?\s*O\.?P\.?\s*\(Com\.?\s*Div\.?\)|"
    r"A\.P\.|RFA\s*\(COMM\)"
    r")\s*(?:No\.?|Nos\.?)?\s*(\d+\s*(?:of|/)\s*\d{4})\b",
    re.IGNORECASE,
)

# Conservative date patterns (skipping server download/signing footers explicitly)
_DATE_TOKEN = (
    r"(?:"
    r"\d{1,2}(?:st|nd|rd|th)?\s+"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"[,.]?\s+(?:19|20)\d{2}"
    r"|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?[,.]?\s+(?:19|20)\d{2}"
    r"|"
    r"\d{1,2}[./\-]\d{1,2}[./\-](?:19|20)\d{2}"
    r")"
)
_LABELED_DATE_RE = re.compile(
    r"(?:Decided\s+on|Pronounced\s+on|Delivered\s+on|Date\s+of\s+(?:Judgment|Judgement|Decision|Order)|DATED)\s*[:\-]\s*"
    + f"({_DATE_TOKEN})",
    re.IGNORECASE,
)
_STANDALONE_DATE_LINE_RE = re.compile(
    r"^\s*(?:%\s*)?" + f"({_DATE_TOKEN})" + r"(?:\s*/[A-Za-z/]+)?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_DOWNLOAD_OR_SIGNING_RE = re.compile(
    r"(?:downloaded\s+from|signing\s+date|signed\s+on|re-verified\s+from)",
    re.IGNORECASE,
)

# SC bracketed Coram e.g. [J. C. SHAH, V. RAMASWAMI AND A. N. GROVER, JJ.]
_SC_CORAM_RE = re.compile(
    r"\[\s*([A-Z][A-Za-z.\s,'\-]+?(?:,\s*(?:AND|&)\s+[A-Z][A-Za-z.\s,'\-]+?)?)\s*,?\s*J{1,2}\.?\s*\]",
    re.MULTILINE,
)

# Legal issue cues
_EXPLICIT_ISSUE_CUE_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"(?:Issue\s+No\.?\s*\d+[^:\n]{0,15}[:\-]\s*([^\n]{15,240}))"
    r"|"
    r"(?:Question(?:s)?\s+(?:which|that)\s+arises?\s+for\s+(?:our\s+)?consideration[^:\n]{0,40}[:\-]\s*(?:\n\s*(?:\(\d+\)|[ivx]+\.)\s*)?([^\n]{15,240}))"
    r")",
    re.IGNORECASE,
)
_WHETHER_ISSUE_RE = re.compile(
    r"(?:(?:^|\n|\s-\s*|\b(?:issue|question|point)\b[^.\n]{0,80}[:\-]\s*)[\"“]?(Whether\s+[^?\n\"]{18,220}\?))",
    re.IGNORECASE,
)

# Operative disposal & procedural cues for conservative classification
_PROCEDURAL_BACK_CUES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bdisposed\s+of\s+as\s+withdrawn\b", re.IGNORECASE), "DISPOSED AS WITHDRAWN"),
    (re.compile(r"\bpermission\s+to\s+withdraw\s+the\s+(?:present\s+)?(?:petition|appeal|suit|application)\b", re.IGNORECASE), "DISPOSED AS WITHDRAWN"),
]
_PROCEDURAL_CAPTION_CUES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\blisted\s+under\s+the\s+caption[,\s\"“]+For\s+Being\s+Mentioned\b", re.IGNORECASE), "FOR BEING MENTIONED"),
    (re.compile(r"\bPre-Delivery\s+Order\b", re.IGNORECASE), "PRE-DELIVERY ORDER"),
]

_INTERIM_NONFINAL_CUES: list[re.Pattern[str]] = [
    re.compile(r"\bobservations\s+in\s+(?:this|the)\s+(?:judgment|order)\s+are\s+only\s+prima\s+facie\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\s+represent\s+any\s+final\s+expression\s+on\s+the\s+merits\b", re.IGNORECASE),
    re.compile(r"\bnot\s+made\s+any\s+observations\s+on\s+the\s+merits\s+of\s+the\s+case\b", re.IGNORECASE),
    re.compile(r"\blist\s+(?:the\s+)?(?:suit|matter|petition|application)\s+on\b", re.IGNORECASE),
]

_FINAL_DISPOSAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b((?:the\s+)?appeals?\s+(?:fails?\s+and\s+(?:is|are)\s+|is\s+hereby\s+|stands?\s+|is\s+|are\s+)?dismissed(?:\s+with\s+(?:costs|no\s+order\s+as\s+to\s+costs))?)\b",
            re.IGNORECASE,
        ),
        "Dismissed",
    ),
    (
        re.compile(
            r"\b((?:the\s+)?appeals?\s+(?:is\s+|are\s+)?partly\s+allowed|partially\s+allow\s+the\s+appeal)\b",
            re.IGNORECASE,
        ),
        "Partly Allowed",
    ),
    (
        re.compile(
            r"\b((?:the\s+)?appeals?\s+(?:is\s+|are\s+)?allowed(?:\s+with\s+(?:costs|no\s+order\s+as\s+to\s+costs))?)\b",
            re.IGNORECASE,
        ),
        "Allowed",
    ),
    (
        re.compile(
            r"\b((?:both\s+the\s+|the\s+)?petitions?(?:,\s*along\s+with\s+pending\s+applications?,?)?\s+(?:stand|stands|is|are)\s+dismissed)\b",
            re.IGNORECASE,
        ),
        "Dismissed",
    ),
    (
        re.compile(
            r"\b((?:the\s+)?(?:arbitration\s+)?(?:petitions?|applications?)\s+(?:is|are|stands?)\s+allowed)\b",
            re.IGNORECASE,
        ),
        "Allowed",
    ),
    (
        re.compile(
            r"\b((?:the\s+)?suit\s+(?:is\s+accordingly,?\s+|stands?\s+|is\s+)?(?:decreed|dismissed|disposed\s+of))\b",
            re.IGNORECASE,
        ),
        "Disposed of",
    ),
    (
        re.compile(
            r"\b([A-Z0-9./()\-\s]{2,40}\s+(?:is|are|stands?)\s+disposed[\s\-]+of(?:\s+as\s+being\s+rendered\s+infructuous|\s+in\s+(?:the\s+)?above\s+terms|\s+accordingly)?)\b",
            re.IGNORECASE,
        ),
        "Disposed of",
    ),
    (
        re.compile(
            r"\b((?:the\s+)?judgment\s+(?:and\s+order\s+)?of\s+the\s+High\s+Court\s+is\s+set\s+aside)\b",
            re.IGNORECASE,
        ),
        "Allowed / Set Aside",
    ),
]


@dataclass(frozen=True)
class ExtractedMetadataResult:
    """Deterministic metadata extraction bundle ready for provenance-preserving persistence."""

    # Document column updates (only missing/derived conservative fields)
    court_name: str | None
    bench_label: str | None
    case_type: str | None
    case_number: str | None
    extracted_order_date: date | None
    disposal_nature: str | None
    document_type: DocumentType
    document_type_basis: str
    # Versioned DocumentMetadata payload
    judges: list[str]
    petitioners: list[str]
    respondents: list[str]
    advocates: dict[str, list[str]]
    statutes_cited: list[str]
    sections_cited: list[str]
    case_citations_mentioned: list[str]
    legal_issues: list[str]
    dispute_category: str | None
    outcome_summary: str | None
    confidence_score: float
    field_provenance_json: dict[str, Any] = field(default_factory=dict)


def _collapse_ws(text: str) -> str:
    return " ".join(text.split()).strip()


def _parse_date_token(raw: str) -> date | None:
    cleaned = _collapse_ws(raw)
    # Remove ordinal suffixes like 01st, 22nd, 3rd, 14th
    cleaned = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace(",", " ")
    cleaned = _collapse_ws(cleaned)

    for fmt in ("%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            pass

    # Match "<Month> <Day> <Year>" or "<Day> <Month> <Year>"
    m_dmy = re.match(r"^(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})$", cleaned)
    if m_dmy:
        day, month_str, year = int(m_dmy.group(1)), m_dmy.group(2).lower(), int(m_dmy.group(3))
        month = _MONTH_MAP.get(month_str)
        if month:
            try:
                return date(year, month, day)
            except ValueError:
                return None

    m_mdy = re.match(r"^([A-Za-z]+)\s+(\d{1,2})\s+(\d{4})$", cleaned)
    if m_mdy:
        month_str, day, year = m_mdy.group(1).lower(), int(m_mdy.group(2)), int(m_mdy.group(3))
        month = _MONTH_MAP.get(month_str)
        if month:
            try:
                return date(year, month, day)
            except ValueError:
                return None

    return None


def _is_plausible_decision_date(candidate: date, document_year: int | None) -> bool:
    if not (1950 <= candidate.year <= 2030):
        return False
    if document_year is not None and abs(candidate.year - document_year) > 1:
        return False
    return True


def _extract_order_date(
    pages: Sequence[DocumentPage],
    document_year: int | None,
) -> tuple[date | None, dict[str, Any] | None]:
    if not pages:
        return (None, None)

    front_pages = pages[:2]
    back_pages = pages[-2:] if len(pages) > 2 else []

    # 1. Explicit labeled date on front or back pages ("Decided on:", "Delivered on:", etc.)
    for page in [*front_pages, *back_pages]:
        text = page.clean_text or ""
        for line in text.splitlines():
            if _DOWNLOAD_OR_SIGNING_RE.search(line):
                continue
            m = _LABELED_DATE_RE.search(line)
            if m:
                parsed = _parse_date_token(m.group(1))
                if parsed and _is_plausible_decision_date(parsed, document_year):
                    return (
                        parsed,
                        {
                            "page_number": page.page_number,
                            "rule": "labeled_date",
                            "snippet": _collapse_ws(line)[:160],
                            "value": parsed.isoformat(),
                        },
                    )

    # 2. Standalone date near signature on back pages (preferring final page)
    for page in reversed(back_pages or front_pages):
        text = page.clean_text or ""
        # Inspect tail lines in reverse so signature block date takes precedence
        lines = text.splitlines()[-30:]
        for line in reversed(lines):
            if _DOWNLOAD_OR_SIGNING_RE.search(line):
                continue
            m = _STANDALONE_DATE_LINE_RE.match(line)
            if m:
                parsed = _parse_date_token(m.group(1))
                if parsed and _is_plausible_decision_date(parsed, document_year):
                    return (
                        parsed,
                        {
                            "page_number": page.page_number,
                            "rule": "signature_footer_date",
                            "snippet": _collapse_ws(line)[:120],
                            "value": parsed.isoformat(),
                        },
                    )

    # 3. Standalone SCR header date on Page 1 (e.g. "October 17, 1969")
    p1 = front_pages[0]
    for line in (p1.clean_text or "").splitlines()[:25]:
        if _DOWNLOAD_OR_SIGNING_RE.search(line):
            continue
        m = _STANDALONE_DATE_LINE_RE.match(line)
        if m:
            parsed = _parse_date_token(m.group(1))
            if parsed and _is_plausible_decision_date(parsed, document_year):
                return (
                    parsed,
                    {
                        "page_number": p1.page_number,
                        "rule": "page_1_header_date",
                        "snippet": _collapse_ws(line)[:120],
                        "value": parsed.isoformat(),
                    },
                )

    return (None, None)


def _extract_case_type_and_docket(
    document: Document,
    pages: Sequence[DocumentPage],
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    existing_case_type = document.case_type
    existing_case_number = document.case_number
    prov: dict[str, Any] | None = None

    # First check case_title for standard HC format if either is missing
    if (not existing_case_type or not existing_case_number) and document.case_title:
        parsed_type, parsed_num = _parse_case_type_and_number(document.case_title)
        if not existing_case_type and parsed_type:
            existing_case_type = parsed_type[:128]
            prov = {
                "rule": "case_title_parse",
                "snippet": document.case_title[:120],
                "value": existing_case_type,
            }
        if not existing_case_number and parsed_num:
            existing_case_number = parsed_num[:128]

    # Check Pages 1-2 for SC / HC case headers when case_type is missing (all 33 SC docs)
    for page in pages[:2]:
        text = page.clean_text or ""
        sc_match = _SC_CASE_HEADER_RE.search(text)
        if sc_match:
            extracted_type = _collapse_ws(sc_match.group(1))[:128]
            docket = f"{extracted_type} No. {_collapse_ws(sc_match.group(2))}"[:128]
            if not existing_case_type:
                existing_case_type = extracted_type
            if not existing_case_number:
                existing_case_number = docket
            prov = {
                "page_number": page.page_number,
                "rule": "sc_page_header_case_type",
                "snippet": _collapse_ws(sc_match.group(0))[:140],
                "docket_case_number": docket,
                "value": existing_case_type,
            }
            break

        hc_match = _HC_CASE_HEADER_RE.search(text)
        if hc_match and (not existing_case_type or not existing_case_number):
            extracted_type = _collapse_ws(hc_match.group(1))[:128]
            docket = f"{extracted_type} {_collapse_ws(hc_match.group(2))}"[:128]
            if not existing_case_type:
                existing_case_type = extracted_type
            if not existing_case_number:
                existing_case_number = docket
            prov = {
                "page_number": page.page_number,
                "rule": "hc_page_header_case_type",
                "snippet": _collapse_ws(hc_match.group(0))[:140],
                "value": existing_case_type,
            }
            break

    return (existing_case_type, existing_case_number, prov)


def _extract_parties(
    document: Document,
    current_metadata: DocumentMetadata | None,
    pages: Sequence[DocumentPage],
) -> tuple[list[str], list[str], dict[str, Any] | None]:
    existing_pet = list(current_metadata.petitioners or []) if current_metadata else []
    existing_resp = list(current_metadata.respondents or []) if current_metadata else []

    if existing_pet and existing_resp:
        return (
            existing_pet,
            existing_resp,
            {
                "rule": "preserved_existing_seed",
                "petitioners": existing_pet,
                "respondents": existing_resp,
            },
        )

    # Try HC title pattern first: "<CASE_TYPE>/<NUM>/<YEAR> of <PET> Vs <RESP>"
    pet, resp = _split_hc_parties(document.case_title)
    if pet or resp:
        final_pet = existing_pet or pet
        final_resp = existing_resp or resp
        return (
            final_pet,
            final_resp,
            {
                "rule": "case_title_party_split",
                "snippet": (document.case_title or "")[:180],
                "petitioners": final_pet,
                "respondents": final_resp,
            },
        )

    # Generic "X versus Y" or "X v. Y" split on case_title
    if document.case_title:
        m = re.match(r"^(.+?)\s+(?:versus|vs\.?|v\.)\s+(.+)$", document.case_title.strip(), re.IGNORECASE)
        if m:
            p = _collapse_ws(m.group(1)).strip(" ,")
            r = _collapse_ws(m.group(2)).strip(" ,")
            final_pet = existing_pet or ([p] if p else [])
            final_resp = existing_resp or ([r] if r else [])
            if final_pet or final_resp:
                return (
                    final_pet,
                    final_resp,
                    {
                        "rule": "case_title_vs_split",
                        "snippet": document.case_title[:180],
                        "petitioners": final_pet,
                        "respondents": final_resp,
                    },
                )

    # Page 1 cause-title block fallback
    if pages:
        p1_head = (pages[0].clean_text or "")[:1800]
        m_cause = re.search(
            r"([A-Z][A-Za-z0-9&.,'()/\-\s]{2,120}?)\s*(?:\.{3,}\s*(?:Petitioner|Appellant|Plaintiff)s?)?\s+"
            r"(?:versus|vs\.?|v\.)\s+"
            r"([A-Z][A-Za-z0-9&.,'()/\-\s]{2,120}?)(?:\s*\.{3,}\s*(?:Respondent|Defendant)s?|\s*\n)",
            p1_head,
            re.IGNORECASE,
        )
        if m_cause:
            p = _collapse_ws(m_cause.group(1)).strip(" ,.")
            r = _collapse_ws(m_cause.group(2)).strip(" ,.")
            if p and r and len(p) <= 120 and len(r) <= 120:
                return (
                    existing_pet or [p],
                    existing_resp or [r],
                    {
                        "page_number": 1,
                        "rule": "page_1_cause_title",
                        "snippet": _collapse_ws(m_cause.group(0))[:180],
                    },
                )

    return (existing_pet, existing_resp, None)


def _extract_judges(
    current_metadata: DocumentMetadata | None,
    pages: Sequence[DocumentPage],
) -> tuple[list[str], dict[str, Any] | None]:
    existing_judges = [j.strip() for j in (current_metadata.judges or []) if str(j).strip()] if current_metadata else []

    extracted_names: list[str] = []
    provenance_hit: dict[str, Any] | None = None

    if pages:
        p1_head = (pages[0].clean_text or "")[:2000]
        # Pattern 1: SC SCR Coram "[A, B AND C, JJ.]"
        m_coram_bracket = _SC_CORAM_RE.search(p1_head)
        if m_coram_bracket:
            raw_list = m_coram_bracket.group(1)
            raw_list = re.sub(r"\bC\.?J\.?I?\.?\b", "", raw_list)
            parts = re.split(r",|\band\b|&", raw_list, flags=re.IGNORECASE)
            candidates = [_collapse_ws(p).strip(" ,.") for p in parts if len(_collapse_ws(p).strip(" ,.")) >= 4]
            # Accept only clean alphabetic judge tokens (avoid noisy OCR fragments)
            clean_candidates = [c for c in candidates if re.match(r"^[A-Za-z.\s'\-]+$", c)]
            if clean_candidates:
                extracted_names = clean_candidates
                provenance_hit = {
                    "page_number": 1,
                    "rule": "sc_coram_brackets",
                    "snippet": _collapse_ws(m_coram_bracket.group(0))[:160],
                }

        # Pattern 2: High Court "CORAM:\nHON'BLE MR. JUSTICE ..."
        if not extracted_names:
            m_hc_coram = re.search(
                r"CORAM\s*:\s*(.+?)(?=\n\s*(?:O\s*R\s*D\s*E\s*R|J\s*U\s*D\s*G\s*M\s*E\s*N\s*T|\d+\.|I\.A\.|%\s|\n\s*\n))",
                p1_head,
                re.IGNORECASE | re.DOTALL,
            )
            if m_hc_coram:
                lines = [_collapse_ws(ln) for ln in m_hc_coram.group(1).splitlines() if "JUSTICE" in ln.upper()]
                if lines:
                    extracted_names = lines[:6]
                    provenance_hit = {
                        "page_number": 1,
                        "rule": "hc_coram_block",
                        "snippet": " ; ".join(lines)[:160],
                    }

    # Merge existing_judges + any newly discovered bench members without dropping clean existing entries
    if not existing_judges:
        return (extracted_names, provenance_hit)

    if len(extracted_names) > len(existing_judges):
        # Preserve existing clean entries and append additional bench members not yet listed by surname
        merged = list(existing_judges)
        existing_lower = " ".join(j.lower() for j in existing_judges)
        for cand in extracted_names:
            surname = cand.split()[-1].lower().strip(".")
            if len(surname) >= 3 and surname not in existing_lower:
                merged.append(cand)
        if len(merged) > len(existing_judges):
            return (merged, provenance_hit)

    return (
        existing_judges,
        {
            "rule": "preserved_existing_seed",
            "judges": existing_judges,
            **({"coram_corroboration": provenance_hit} if provenance_hit else {}),
        },
    )


def _clean_counsel_block(raw_block: str) -> list[str]:
    collapsed = _collapse_ws(raw_block)
    # Remove trailing role noise
    collapsed = re.sub(r"\b(?:with|assisted\s+by)\b", ",", collapsed, flags=re.IGNORECASE)
    parts = [p.strip(" .;:") for p in re.split(r",|;", collapsed)]
    cleaned: list[str] = []
    skip_exact = {
        "adv",
        "adv.",
        "advocate",
        "advocates",
        "sr. adv",
        "sr. adv.",
        "sr. advocate",
        "senior advocate",
        "cgsc",
        "sc",
        "standing counsel",
        "govt. pleader",
        "government pleader",
        "for the petitioner",
        "for the respondent",
        "for petitioner",
        "for respondent",
        "none",
        "n/a",
    }
    pending_honorific: str | None = None
    for part in parts:
        if not part:
            continue
        low = part.lower().strip(".")
        if low in skip_exact:
            continue
        if re.match(r"^(?:Mr|Ms|Mrs|Dr|Shri|Smt|Sr)\.?\s*$", part, re.IGNORECASE):
            pending_honorific = part
            continue
        if pending_honorific:
            part = f"{pending_honorific} {part}"
            pending_honorific = None
        if len(part) < 3 or len(part) > 80:
            continue
        # Reject lines that bled into body prose
        if any(word in part.lower() for word in ("coram:", "versus", "judgment", "order", "heard on")):
            continue
        if part not in cleaned:
            cleaned.append(part)
    return cleaned[:12]


def _extract_advocates(pages: Sequence[DocumentPage]) -> tuple[dict[str, list[str]], dict[str, Any] | None]:
    if not pages:
        return ({}, None)

    front_text = "\n".join((p.clean_text or "")[:2800] for p in pages[:2])
    advocates: dict[str, list[str]] = {}
    provenance: dict[str, Any] = {"page_number": 1}

    # Delhi HC style: "Petitioner\nThrough:\n...\nversus"
    m_pet_through = re.search(
        r"(?:\.{2,}\s*(?:Petitioner|Appellant|Plaintiff|Claimant)s?)\s+Through\s*:\s*(.+?)(?=\n\s*(?:versus|vs\.?|\.{2,}\s*Respondent|CORAM:))",
        front_text,
        re.IGNORECASE | re.DOTALL,
    )
    if m_pet_through:
        pet_list = _clean_counsel_block(m_pet_through.group(1))
        if pet_list:
            advocates["petitioner"] = pet_list
            provenance["petitioner_rule"] = "hc_through_block"

    m_resp_through = re.search(
        r"(?:\.{2,}\s*(?:Respondent|Defendant)s?)\s+Through\s*:\s*(.+?)(?=\n\s*(?:CORAM:|O\s*R\s*D\s*E\s*R|J\s*U\s*D\s*G\s*M\s*E\s*N\s*T|%\s))",
        front_text,
        re.IGNORECASE | re.DOTALL,
    )
    if m_resp_through:
        resp_list = _clean_counsel_block(m_resp_through.group(1))
        if resp_list:
            advocates["respondent"] = resp_list
            provenance["respondent_rule"] = "hc_through_block"

    # Calcutta / Madras HC style: "For the Petitioner : ... For the Respondent : ..."
    if "petitioner" not in advocates:
        m_for_pet = re.search(
            r"For\s+(?:the\s+)?(?:Petitioner|Appellant|Plaintiff)(?:s|\(s\))?\s*:\s*(.+?)(?=\n\s*(?:For\s+(?:the\s+)?Respondent|CORAM:|Last\s+Heard|Delivered|Present:))",
            front_text,
            re.IGNORECASE | re.DOTALL,
        )
        if m_for_pet:
            pet_list = _clean_counsel_block(m_for_pet.group(1))
            if pet_list:
                advocates["petitioner"] = pet_list
                provenance["petitioner_rule"] = "hc_for_party_block"

    if "respondent" not in advocates:
        m_for_resp = re.search(
            r"For\s+(?:the\s+)?(?:Respondent|Defendant)(?:s|\(s\))?\s*:\s*(.+?)(?=\n\s*(?:CORAM:|Last\s+Heard|Delivered|Reserved|Present:|1\.))",
            front_text,
            re.IGNORECASE | re.DOTALL,
        )
        if m_for_resp:
            resp_list = _clean_counsel_block(m_for_resp.group(1))
            if resp_list:
                advocates["respondent"] = resp_list
                provenance["respondent_rule"] = "hc_for_party_block"

    return (advocates, provenance if advocates else None)


def _extract_statutes_and_sections(
    pages: Sequence[DocumentPage],
) -> tuple[list[str], list[str], dict[str, Any]]:
    statutes: list[str] = []
    statutes_prov: dict[str, int] = {}
    sections: list[str] = []
    sections_prov: dict[str, int] = {}

    for page in pages:
        text = page.clean_text or ""
        if not text:
            continue

        # Canonical known Acts first
        for pattern, canonical_name in _CANONICAL_STATUTES:
            if pattern.search(text):
                if canonical_name not in statutes_prov:
                    statutes.append(canonical_name)
                    statutes_prov[canonical_name] = page.page_number

        # Generic Act name + Year fallback
        for m in _GENERIC_ACT_RE.finditer(text):
            act_title = _collapse_ws(m.group(1))
            act_year = m.group(2)
            # Reject unbalanced parentheses (OCR or partial clause fragments)
            if act_title.count("(") != act_title.count(")"):
                continue
            first_word = act_title.split()[0].lower().strip(".")
            if first_word in _GENERIC_ACT_STOPWORDS or len(act_title) < 6 or len(act_title) > 90:
                continue
            formatted = f"{act_title}, {act_year}"
            # Avoid adding duplicate/substring variants of canonical statutes
            formatted_low = formatted.lower()
            if any(formatted_low == s.lower() or s.lower() in formatted_low for s in statutes):
                continue
            if formatted not in statutes_prov:
                statutes.append(formatted)
                statutes_prov[formatted] = page.page_number
                if len(statutes) >= 25:
                    break

        # Statutory sections / articles / CPC orders
        for m in _SECTION_RE.finditer(text):
            raw_sec = _collapse_ws(m.group(0))
            # Normalize plural capitalization cleanly e.g. "section 34" -> "Section 34"
            normalized_sec = re.sub(r"^section(s?)\b", r"Section\1", raw_sec, flags=re.IGNORECASE)
            normalized_sec = re.sub(r"^article(s?)\b", r"Article\1", normalized_sec, flags=re.IGNORECASE)
            normalized_sec = re.sub(r"^order\b", "Order", normalized_sec, flags=re.IGNORECASE)
            normalized_sec = re.sub(r"\brule(s?)\b", r"Rule\1", normalized_sec, flags=re.IGNORECASE)
            if len(normalized_sec) > 60:
                continue
            if normalized_sec not in sections_prov and len(sections) < 30:
                sections.append(normalized_sec)
                sections_prov[normalized_sec] = page.page_number

    return (
        statutes,
        sections,
        {
            "statute_first_pages": statutes_prov,
            "section_first_pages": sections_prov,
        },
    )


def _extract_legal_issues(pages: Sequence[DocumentPage]) -> tuple[list[str], list[dict[str, Any]]]:
    issues: list[str] = []
    provenance: list[dict[str, Any]] = []
    seen_low: set[str] = set()

    # Check first 6 pages where issues/questions for consideration are normally framed
    for page in pages[:6]:
        text = page.clean_text or ""
        if not text:
            continue

        for m in _EXPLICIT_ISSUE_CUE_RE.finditer(text):
            cand = _collapse_ws(m.group(1) or m.group(2) or "")
            if 15 <= len(cand) <= 260 and cand.lower() not in seen_low:
                seen_low.add(cand.lower())
                issues.append(cand)
                provenance.append({"page_number": page.page_number, "issue": cand})
                if len(issues) >= 5:
                    return (issues, provenance)

        for m in _WHETHER_ISSUE_RE.finditer(text):
            cand = _collapse_ws(m.group(1))
            if 15 <= len(cand) <= 260 and cand.lower() not in seen_low:
                seen_low.add(cand.lower())
                issues.append(cand)
                provenance.append({"page_number": page.page_number, "issue": cand})
                if len(issues) >= 5:
                    return (issues, provenance)

    return (issues, provenance)


def _extract_disposal_and_type(
    document: Document,
    pages: Sequence[DocumentPage],
    statutes: list[str],
) -> tuple[str | None, str | None, DocumentType, str, dict[str, Any]]:
    existing_disposal = (document.disposal_nature or "").strip() or None
    if document.needs_ocr or not pages:
        return (
            existing_disposal,
            None,
            DocumentType.UNKNOWN,
            "Kept unknown: document flagged for OCR or lacks extracted pages.",
            {"rule": "conservative_ocr_or_empty_guard"},
        )

    total_chars = sum(len((p.clean_text or "").strip()) for p in pages)
    if total_chars < 200:
        return (
            existing_disposal,
            None,
            DocumentType.UNKNOWN,
            "Kept unknown: total extracted text is under 200 characters.",
            {"rule": "conservative_short_text_guard", "total_chars": total_chars},
        )

    front_text = "\n".join((p.clean_text or "") for p in pages[:2])
    back_pages = pages[-2:] if len(pages) >= 2 else pages
    back_text_by_page = [(p.page_number, (p.clean_text or "")) for p in back_pages]

    # 1. Check explicit operative disposal matches in back pages
    matched_disposal: str | None = None
    matched_outcome_sentence: str | None = None
    matched_page: int | None = None

    for page_num, page_text in reversed(back_text_by_page):
        # Scan paragraphs/sentences on back page
        cleaned_lines = [
            ln for ln in page_text.splitlines() if not _DOWNLOAD_OR_SIGNING_RE.search(ln)
        ]
        cleaned_page = "\n".join(cleaned_lines)
        for pattern, disposal_label in _FINAL_DISPOSAL_PATTERNS:
            m = pattern.search(cleaned_page)
            if m:
                matched_disposal = disposal_label
                matched_page = page_num
                # Expand to the surrounding sentence for verbatim outcome_summary
                start = max(0, cleaned_page.rfind("\n", 0, m.start()) + 1)
                end = cleaned_page.find("\n", m.end())
                if end == -1:
                    end = len(cleaned_page)
                # Try one line further if sentence spans lines cleanly
                next_nl = cleaned_page.find("\n", min(len(cleaned_page), end + 1))
                candidate_snippet = _collapse_ws(cleaned_page[start:end])
                if next_nl != -1 and not candidate_snippet.endswith((".", "!", ")")):
                    candidate_snippet = _collapse_ws(cleaned_page[start:next_nl])
                matched_outcome_sentence = candidate_snippet[:320]
                break
        if matched_outcome_sentence:
            break

    # 2. Check procedural-only & interim non-final markers conservatively
    # Caption markers may appear on front/back pages; withdrawal cues must appear on operative back pages
    front_plus_back = front_text + "\n" + "\n".join(txt for _, txt in back_text_by_page)
    back_only_text = "\n".join(txt for _, txt in back_text_by_page)
    for proc_pat, proc_label in _PROCEDURAL_CAPTION_CUES:
        m_proc = proc_pat.search(front_plus_back)
        if m_proc:
            snippet = _collapse_ws(m_proc.group(0))
            return (
                existing_disposal or matched_disposal or proc_label,
                matched_outcome_sentence or snippet,
                DocumentType.PROCEDURAL_ORDER,
                f'Procedural order indicator matched verbatim: "{snippet}"',
                {
                    "rule": "explicit_procedural_caption_marker",
                    "matched_text": snippet,
                    "page_number": matched_page or 1,
                },
            )
    for proc_pat, proc_label in _PROCEDURAL_BACK_CUES:
        m_proc = proc_pat.search(back_only_text)
        if m_proc:
            snippet = _collapse_ws(m_proc.group(0))
            return (
                existing_disposal or matched_disposal or proc_label,
                matched_outcome_sentence or snippet,
                DocumentType.PROCEDURAL_ORDER,
                f'Procedural order indicator matched verbatim: "{snippet}"',
                {
                    "rule": "explicit_procedural_operative_marker",
                    "matched_text": snippet,
                    "page_number": matched_page or pages[-1].page_number,
                },
            )

    # Check if there is an explicit interim / non-final merits reservation
    for interim_pat in _INTERIM_NONFINAL_CUES:
        m_int = interim_pat.search(front_plus_back)
        if m_int:
            is_appeal = bool(
                document.case_type
                and any(tok in document.case_type.lower() for tok in ("appeal", "fao", "arb. a"))
            )
            snippet = _collapse_ws(m_int.group(0))
            if is_appeal:
                return (
                    existing_disposal or matched_disposal,
                    matched_outcome_sentence,
                    DocumentType.UNKNOWN,
                    (
                        "Kept unknown: appellate proceeding contains explicit non-finality "
                        f'reservation ("{snippet}").'
                    ),
                    {
                        "rule": "ambiguous_interim_appeal_guard",
                        "matched_text": snippet,
                        "page_number": matched_page or pages[-1].page_number,
                    },
                )
            return (
                existing_disposal or matched_disposal,
                matched_outcome_sentence,
                DocumentType.INTERIM_ORDER,
                f'Interim / prima-facie order marker matched verbatim: "{snippet}"',
                {
                    "rule": "explicit_interim_nonfinal_marker",
                    "matched_text": snippet,
                    "page_number": matched_page or pages[-1].page_number,
                },
            )

    # 3. Conservative final_judgment classification:
    # Requires substantive body (>= 2 pages OR >= 1500 chars) AND explicit final disposal sentence on last 2 pages
    has_substantive_body = len(pages) >= 2 or total_chars >= 1500
    if has_substantive_body and matched_outcome_sentence and matched_page is not None:
        final_disposal = existing_disposal or matched_disposal
        basis = (
            f'Substantive body ({len(pages)} page(s)) with explicit operative disposal on Page '
            f'{matched_page}: "{matched_outcome_sentence[:180]}"'
        )
        return (
            final_disposal,
            matched_outcome_sentence,
            DocumentType.FINAL_JUDGMENT,
            basis,
            {
                "rule": "substantive_body_plus_operative_disposal",
                "page_number": matched_page,
                "snippet": matched_outcome_sentence[:200],
                "statutes_detected": len(statutes),
            },
        )

    # 4. Otherwise stay conservatively unknown
    reason = (
        f"Kept unknown: no unambiguous final operative disposal or procedural order phrase "
        f"found on concluding pages (pages={len(pages)})."
    )
    return (
        existing_disposal or matched_disposal,
        matched_outcome_sentence,
        DocumentType.UNKNOWN,
        reason,
        {
            "rule": "conservative_unknown_default",
            "pages": len(pages),
        },
    )


def _infer_dispute_category(
    document: Document,
    current_metadata: DocumentMetadata | None,
    statutes: list[str],
    pages: Sequence[DocumentPage],
) -> tuple[str | None, dict[str, Any] | None]:
    existing_cat = (current_metadata.dispute_category or "").strip() if current_metadata else ""
    if existing_cat:
        return (
            existing_cat,
            {"rule": "preserved_existing_seed", "value": existing_cat},
        )

    statutes_lower = " | ".join(statutes).lower()
    case_type_lower = (document.case_type or "").lower()
    title_lower = (document.case_title or "").lower()
    front_text = "\n".join((p.clean_text or "")[:3000] for p in pages[:2]).lower()

    rules: list[tuple[bool, str, str]] = [
        (
            "insolvency and bankruptcy code" in statutes_lower or "corporate insolvency resolution" in front_text,
            "Insolvency & Bankruptcy",
            "Matched IBC / CIRP statutory reference",
        ),
        (
            any(k in case_type_lower for k in ("arb.", "o.m.p", "arbitration"))
            or any(
                k in front_text
                for k in (
                    "arbitration and conciliation act",
                    "arbitration act, 1940",
                    "arbitral award",
                    "arbitral tribunal",
                )
            ),
            "Arbitration & Conciliation",
            "Matched Arbitration statute on front pages or arbitration docket header",
        ),
        (
            any(k in statutes_lower for k in ("patents act", "trade marks act", "copyright act")),
            "Intellectual Property",
            "Matched IP statute (Patents / Trade Marks / Copyright)",
        ),
        (
            "electricity act" in statutes_lower or "power purchase agreement" in front_text,
            "Energy & Regulatory",
            "Matched Electricity Act / PPA",
        ),
        (
            any(k in front_text for k in ("rent control", "eviction control", "pre-emption", "tenancy act")),
            "Property, Tenancy & Rent Control",
            "Matched Rent Control / Tenancy / Pre-emption",
        ),
        (
            "indian contract act" in statutes_lower
            or "specific relief act" in statutes_lower
            or "bank guarantee" in front_text
            or "commercial courts act" in statutes_lower
            or "(comm" in case_type_lower
            or "com.div" in case_type_lower,
            "Commercial Contract & Civil Remedies",
            "Matched Contract / Specific Relief / Commercial Courts cues",
        ),
        (
            "constitution of india" in statutes_lower or "writ petition" in case_type_lower,
            "Constitutional & Administrative Law",
            "Matched Constitution of India / Writ Petition",
        ),
        (
            "code of civil procedure" in statutes_lower or "limitation act" in statutes_lower,
            "Civil Procedure & Jurisdiction",
            "Matched CPC / Limitation Act",
        ),
    ]

    for matched, category, reason in rules:
        if matched:
            return (
                category,
                {"rule": "deterministic_statute_domain", "reason": reason, "value": category},
            )

    return (None, None)


def _detect_commercial_indicators(
    document: Document,
    statutes: list[str],
    pages: Sequence[DocumentPage],
) -> list[str]:
    indicators: list[str] = []
    if document.case_type and any(
        tok in document.case_type.upper() for tok in ("COMM", "COM.DIV", "ARB.")
    ):
        indicators.append(f"Docket prefix: {document.case_type}")
    for st in statutes:
        if st in {
            "Commercial Courts Act, 2015",
            "Arbitration and Conciliation Act, 1996",
            "Insolvency and Bankruptcy Code, 2016",
            "Patents Act, 1970",
            "Trade Marks Act, 1999",
            "Copyright Act, 1957",
            "Negotiable Instruments Act, 1881",
            "Micro, Small and Medium Enterprises Development Act, 2006",
            "SARFAESI Act, 2002",
        }:
            indicators.append(f"Statute: {st}")
    if any("bank guarantee" in (p.clean_text or "").lower() for p in pages[:3]):
        indicators.append("Term: bank guarantee")
    return indicators


def extract_document_metadata(
    document: Document,
    pages: Sequence[DocumentPage],
    *,
    current_metadata: DocumentMetadata | None = None,
    existing_citations: Sequence[ExtractedCitation] | None = None,
) -> ExtractedMetadataResult:
    """Deterministically extract structured metadata and field provenance from DB pages."""
    ordered_pages = sorted(pages, key=lambda p: p.page_number)
    provenance: dict[str, Any] = {
        "extractor_version": EXTRACTOR_VERSION,
        "base_seed_provenance": (
            current_metadata.field_provenance_json if current_metadata else None
        ),
        "commercial_status_policy": (
            f"Preserved '{document.commercial_status.value}' (requires human review)."
        ),
    }

    # 1. Court name (preserve non-empty DB value; conservative header fallback only if None)
    court_name = document.court_name
    if not court_name and ordered_pages:
        p1_upper = (ordered_pages[0].clean_text or "")[:1000].upper()
        if "SUPREME COURT OF INDIA" in p1_upper:
            court_name = "Supreme Court of India"
        elif "HIGH COURT OF DELHI" in p1_upper:
            court_name = "High Court of Delhi"
        elif "MADRAS HIGH COURT" in p1_upper or "HIGH COURT OF JUDICATURE AT MADRAS" in p1_upper:
            court_name = "Madras High Court"
        elif "HIGH COURT AT CALCUTTA" in p1_upper:
            court_name = "Calcutta High Court"
        if court_name:
            provenance["court_name"] = {"page_number": 1, "rule": "page_1_court_header", "value": court_name}

    # 2. Bench label (preserve non-empty; do not fabricate HC seat name for SC)
    bench_label = document.bench_label
    if not bench_label and court_name and "high court" in court_name.lower() and ordered_pages:
        p1_head = (ordered_pages[0].clean_text or "")[:1200]
        if re.search(r"\bORIGINAL\s+SIDE\b", p1_head, re.IGNORECASE) and "calcutta" in court_name.lower():
            bench_label = "Calcutta Original Side"
            provenance["bench_label"] = {"page_number": 1, "rule": "hc_side_header", "value": bench_label}

    # 3. Case type / number
    case_type, case_number, case_prov = _extract_case_type_and_docket(document, ordered_pages)
    if case_prov:
        provenance["case_type"] = case_prov

    # 4. Extracted order date from text (independent of parquet_decision_date / filename_date)
    extracted_order_date, date_prov = _extract_order_date(ordered_pages, document.year)
    if date_prov:
        provenance["extracted_order_date"] = date_prov

    # 5. Petitioners & Respondents
    petitioners, respondents, party_prov = _extract_parties(
        document, current_metadata, ordered_pages
    )
    if party_prov:
        provenance["parties"] = party_prov

    # 6. Judges
    judges, judges_prov = _extract_judges(current_metadata, ordered_pages)
    if judges_prov:
        provenance["judges"] = judges_prov

    # 7. Advocates
    advocates, adv_prov = _extract_advocates(ordered_pages)
    if adv_prov:
        provenance["advocates"] = adv_prov

    # 8. Statutes & Sections
    statutes_cited, sections_cited, stat_prov = _extract_statutes_and_sections(ordered_pages)
    provenance["statutes_and_sections"] = stat_prov

    # 9. Case citations mentioned (authoritative from ExtractedCitation DB rows)
    seen_cits: set[str] = set()
    case_citations_mentioned: list[str] = []
    for cit in existing_citations or []:
        label = (
            f"{cit.cited_case_title} ({cit.normalized_citation})"
            if cit.cited_case_title
            else cit.normalized_citation
        )
        if label and label not in seen_cits:
            seen_cits.add(label)
            case_citations_mentioned.append(label)
        if len(case_citations_mentioned) >= 40:
            break
    if case_citations_mentioned:
        provenance["case_citations_mentioned"] = {
            "source": "extracted_citations_table",
            "count": len(case_citations_mentioned),
        }

    # 10. Legal issues
    legal_issues, issues_prov = _extract_legal_issues(ordered_pages)
    if issues_prov:
        provenance["legal_issues"] = issues_prov

    # 11. Disposal nature, outcome summary & conservative document_type
    disposal_nature, outcome_summary, document_type, document_type_basis, type_prov = (
        _extract_disposal_and_type(document, ordered_pages, statutes_cited)
    )
    provenance["document_type"] = type_prov
    if outcome_summary:
        provenance["outcome_summary"] = {
            "page_number": type_prov.get("page_number"),
            "snippet": outcome_summary,
        }

    # 12. Dispute category (legal domain)
    dispute_category, cat_prov = _infer_dispute_category(
        document, current_metadata, statutes_cited, ordered_pages
    )
    if cat_prov:
        provenance["dispute_category"] = cat_prov

    # 13. Non-mutating commercial cue indicators for research transparency
    commercial_indicators = _detect_commercial_indicators(document, statutes_cited, ordered_pages)
    if commercial_indicators:
        provenance["commercial_indicators"] = commercial_indicators

    # Conservative deterministic confidence reflecting completeness of structured evidence
    populated_signals = sum(
        [
            bool(court_name),
            bool(case_number),
            bool(extracted_order_date),
            bool(petitioners and respondents),
            bool(judges),
            bool(statutes_cited),
            bool(outcome_summary),
            document_type != DocumentType.UNKNOWN,
        ]
    )
    confidence_score = round(populated_signals / 8.0, 3)

    return ExtractedMetadataResult(
        court_name=court_name,
        bench_label=bench_label,
        case_type=case_type,
        case_number=case_number,
        extracted_order_date=extracted_order_date,
        disposal_nature=disposal_nature,
        document_type=document_type,
        document_type_basis=document_type_basis,
        judges=judges,
        petitioners=petitioners,
        respondents=respondents,
        advocates=advocates,
        statutes_cited=statutes_cited,
        sections_cited=sections_cited,
        case_citations_mentioned=case_citations_mentioned,
        legal_issues=legal_issues,
        dispute_category=dispute_category,
        outcome_summary=outcome_summary,
        confidence_score=confidence_score,
        field_provenance_json=provenance,
    )
