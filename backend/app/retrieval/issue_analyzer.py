"""Deterministic legal issue, procedural-stage, and controlled query-expansion analyzer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_SECTION_REF_RE = re.compile(
    r"\b(?:Section(?:s)?\s+\d+[A-Z]{0,2}(?:\([^)\s]{1,8}\))*|"
    r"Article(?:s)?\s+\d+[A-Z]?(?:\([^)\s]{1,8}\))*|"
    r"Order\s+[IVXLC\d]+\s+Rule(?:s)?\s+\d+)\b",
    re.IGNORECASE,
)

_ACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bArbitration\s+(?:and\s+Conciliation\s+)?Act(?:,?\s*(?:1996|1940))?\b", re.IGNORECASE), "Arbitration and Conciliation Act, 1996"),
    (re.compile(r"\bCommercial\s+Courts\s+Act(?:,?\s*2015)?\b", re.IGNORECASE), "Commercial Courts Act, 2015"),
    (re.compile(r"\bSpecific\s+Relief\s+Act(?:,?\s*1963)?\b|\bSRA\b", re.IGNORECASE), "Specific Relief Act, 1963"),
    (re.compile(r"\b(?:Indian\s+)?Contract\s+Act(?:,?\s*1872)?\b", re.IGNORECASE), "Indian Contract Act, 1872"),
    (re.compile(r"\bInsolvency\s+and\s+Bankruptcy\s+Code(?:,?\s*2016)?\b|\bIBC\b", re.IGNORECASE), "Insolvency and Bankruptcy Code, 2016"),
    (re.compile(r"\bLimitation\s+Act(?:,?\s*1963)?\b", re.IGNORECASE), "Limitation Act, 1963"),
    (re.compile(r"\b(?:Code\s+of\s+Civil\s+Procedure|CPC)(?:,?\s*1908)?\b", re.IGNORECASE), "Code of Civil Procedure, 1908"),
    (re.compile(r"\bPatents?\s+Act(?:,?\s*1970)?\b", re.IGNORECASE), "Patents Act, 1970"),
]


@dataclass(frozen=True)
class LegalIssueProfile:
    """Structured deterministic decomposition of a user's legal research question."""

    original_query: str
    main_question: str
    legal_concepts: list[str]
    requested_principle: str
    statutory_provisions: list[str]
    legal_category: str
    procedural_stage: str
    question_nature: str
    issue_distinctions: list[str] = field(default_factory=list)
    expansion_terms: list[str] = field(default_factory=list)
    expanded_query: str = ""

    def to_dict(self) -> dict[str, object]:
        """Serialize issue profile cleanly for API telemetry and prompt metadata."""
        return {
            "original_query": self.original_query,
            "main_question": self.main_question,
            "legal_concepts": self.legal_concepts,
            "requested_principle": self.requested_principle,
            "statutory_provisions": self.statutory_provisions,
            "legal_category": self.legal_category,
            "procedural_stage": self.procedural_stage,
            "question_nature": self.question_nature,
            "issue_distinctions": self.issue_distinctions,
            "expansion_terms": self.expansion_terms,
            "expanded_query": self.expanded_query,
        }


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip().lower()
        if item.strip() and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def analyze_legal_issue(query: str) -> LegalIssueProfile:
    """Deterministically analyze the legal question, procedural stage, and controlled synonyms."""
    cleaned = " ".join(query.split()).strip()
    low = cleaned.lower()

    # 1. Extract statutory anchors explicitly present in the query
    provisions: list[str] = []
    for m in _SECTION_REF_RE.finditer(cleaned):
        provisions.append(" ".join(m.group(0).split()))
    for act_re, act_name in _ACT_PATTERNS:
        if act_re.search(cleaned):
            provisions.append(act_name)
    provisions = _dedupe(provisions)

    # 2. Detect explicit concepts present in the query (without conflating topics)
    has_fraud = bool(re.search(r"\bfraud(?:ulent|ulently)?\b", low))
    has_bank_guarantee = bool(re.search(r"\bbank\s+guarantee|letter\s+of\s+credit|encashment|irretrievable\b", low))
    has_arbitrability_or_ref = bool(
        re.search(
            r"\b(?:arbitrab(?:le|ility)|non[\s\-]?arbitrab(?:le|ility)|refer(?:red|ring|ence)?\s+to\s+arbitration|"
            r"serious\s+fraud|simple\s+fraud|ordinary\s+fraud|section\s+8\b|section\s+11)\b",
            low,
        )
    )
    has_sec34_or_award = bool(
        re.search(
            r"\b(?:section\s+34|set\s+aside|setting\s+aside|patent\s+illegality|"
            r"public\s+policy|induced\s+or\s+affected\s+by\s+fraud|arbitral\s+award)\b",
            low,
        )
    )
    has_unilateral = bool(re.search(r"\bunilateral|section\s+12\(5\)|perkins|ineligib|recusal|substitut", low))
    has_interim = bool(re.search(r"\b(?:interim|injunction|restrain|section\s+9\b|section\s+17\b|order\s+xxxix|prima\s+facie|special\s+equities)\b", low))
    has_spec_perf = bool(re.search(r"\bspecific\s+performance|determinable|specific\s+relief|section\s+41\(ha\)|section\s+14\(d\)|section\s+20a\b", low))
    has_limitation = bool(re.search(r"\blimitation|condon|delay|section\s+5\b|section\s+34\(3\)|time[\s\-]?barred|maintainab", low))
    has_damages = bool(re.search(r"\b(?:liquidated\s+damages|section\s+73\b|section\s+74\b|hudson|emden|eichleay|overhead|compensation|recovery\s+of\s+money)\b", low))
    has_ibc = bool(re.search(r"\b(?:insolvency|ibc|resolution\s+plan|moratorium|section\s+31\b|section\s+14\b|nclt|extinguish)\b", low))
    has_appeal_proc = bool(re.search(r"\b(?:section\s+37\b|section\s+13\(1a\)|appellate|appeal|order\s+(?:vi|6|xiii[\s\-]?a)|amendment\s+of\s+pleading|subsequent\s+events)\b", low))
    has_contract = bool(re.search(r"\b(?:breach\s+of\s+contract|essence\s+of\s+(?:the\s+)?contract|section\s+55\b|section\s+63\b|rescission|contra\s+proferentem|service\s+tax|contractual\s+waiver)\b|\bwaiver\b(?!.*jurisdiction)", low))
    has_jurisdiction_gen = bool(re.search(r"\b(?:subject[\s\-]?matter\s+jurisdiction|statutory\s+tribunal|civil\s+court|commercial\s+court|estoppel|res\s+judicata|want\s+of\s+jurisdiction)\b|\bjurisdiction\b", low))

    # 3. Determine procedural_stage, legal_category, question_nature, requested_principle, distinctions, and controlled expansions
    concepts: list[str] = []
    distinctions: list[str] = []
    expansion_terms: list[str] = []

    if has_arbitrability_or_ref and has_fraud:
        legal_category = "jurisdiction_arbitrability"
        procedural_stage = "pre_reference"
        question_nature = "jurisdiction"
        requested_principle = (
            "Legal principles and tests governing whether allegations of fraud render a contractual "
            "dispute non-arbitrable or bar reference to arbitration."
        )
        concepts = ["arbitrability of fraud", "reference to arbitration", "serious vs. simple fraud"]
        distinctions = [
            "Pre-reference arbitrability / referral of fraud allegations (Sections 8/11) vs. post-award setting aside of an award induced by fraud (Section 34(2)(b)(ii) Explanation 1).",
            "Judicial test established by courts vs. unaccepted party/counsel assertions or consent orders waiving fraud pleas.",
            "Arbitrability of contractual fraud vs. bank-guarantee invocation fraud standards.",
        ]
        # Controlled additive synonyms only for pre-reference arbitrability & fraud
        for term in ("non-arbitrable", "allegations of fraud", "serious fraud", "reference to arbitration"):
            if term not in low:
                expansion_terms.append(term)

    elif has_bank_guarantee:
        legal_category = "interim_relief"
        procedural_stage = "interim_stage"
        question_nature = "remedies"
        requested_principle = (
            "Standards for granting or refusing an injunction against invocation or encashment "
            "of an unconditional bank guarantee (egregious fraud, irretrievable injustice, special equities)."
        )
        concepts = ["unconditional bank guarantee", "egregious fraud", "irretrievable injustice", "special equities"]
        if has_fraud:
            distinctions = [
                "Egregious fraud vitiating the underlying foundation of a bank guarantee vs. fraud in post-award Section 34 challenges or pre-reference arbitrability.",
            ]
        for term in ("irretrievable injustice", "special equities", "unconditional bank guarantee"):
            if term not in low:
                expansion_terms.append(term)

    elif has_sec34_or_award and has_fraud:
        legal_category = "award_challenge"
        procedural_stage = "post_award_challenge"
        question_nature = "interpretation"
        requested_principle = (
            "Grounds for setting aside an arbitral award when the making of the award was induced "
            "or affected by fraud or corruption under Section 34(2)(b)(ii) Explanation 1(i)."
        )
        concepts = ["Section 34(2)(b)(ii)", "award induced by fraud", "public policy of India"]
        distinctions = [
            "Fraud or corruption inducing the making of an arbitral award (Section 34) vs. pre-reference arbitrability of contractual fraud allegations.",
            "Statutory text of Section 34 Explanation 1(i) vs. judicial threshold applied to egregious fraud.",
        ]
        for term in ("induced or affected by fraud", "public policy", "Explanation 1"):
            if term not in low:
                expansion_terms.append(term)

    elif has_unilateral or (has_arbitrability_or_ref and not has_sec34_or_award):
        legal_category = "jurisdiction_arbitrability"
        procedural_stage = "pre_reference"
        question_nature = "jurisdiction"
        requested_principle = (
            "Validity of arbitration agreement/appointment, unilateral arbitrator appointment (Section 12(5)), "
            "or Section 11(6) appointment and substitution principles."
        )
        concepts = ["arbitration agreement", "Section 11(6)", "Section 12(5) ineligibility"]
        distinctions = [
            "Threshold eligibility/appointment of arbitrator (pre-reference) vs. post-award merit review under Section 34.",
        ]
        for term in ("Section 11(6)", "Section 12(5)", "unilateral appointment"):
            if term.lower() not in low and any(w in low for w in ("unilateral", "12(5)", "perkins", "appoint", "recus")):
                expansion_terms.append(term)

    elif has_limitation:
        legal_category = "limitation"
        procedural_stage = "post_award_challenge" if has_sec34_or_award else "procedure"
        question_nature = "procedure"
        requested_principle = (
            "Statutory limitation period, express exclusion of Section 5 of the Limitation Act, "
            "or permissibility of belated amendments after limitation expiry."
        )
        concepts = ["statutory limitation", "Section 34(3)", "Section 5 Limitation Act"]
        distinctions = [
            "Strict statutory cap ('but not thereafter') vs. condonation discretion under Limitation Act Section 5.",
        ]
        if "34(3)" in low and "but not thereafter" not in low:
            expansion_terms.append("but not thereafter")

    elif has_spec_perf:
        legal_category = "specific_performance"
        procedural_stage = "interim_stage" if has_interim else "substantive"
        question_nature = "remedies"
        requested_principle = (
            "Enforceability of specific performance, determinable commercial contracts under Section 14(d), "
            "and infrastructure injunction bar under Sections 20A/41(ha) of the Specific Relief Act."
        )
        concepts = ["Specific Relief Act, 1963", "determinable contract", "Section 41(ha)"]
        distinctions = [
            "Substantive bar on specific performance of determinable contracts vs. interim protective powers under Section 9.",
        ]

    elif has_sec34_or_award:
        legal_category = "award_challenge"
        procedural_stage = "post_award_challenge"
        question_nature = "interpretation"
        requested_principle = (
            "Scope of judicial interference under Section 34 (patent illegality, fundamental policy of Indian law, "
            "perversity, and requirement of intelligible reasons under Section 31(3))."
        )
        concepts = ["Section 34 setting aside", "patent illegality", "public policy", "reasoned award"]
        distinctions = [
            "Narrow supervisory review under Section 34 vs. merits re-appreciation of evidence.",
        ]
        if "patent illegality" in low and "34(2a)" not in low and "34(2-a)" not in low:
            expansion_terms.append("Section 34(2A)")

    elif has_ibc:
        legal_category = "insolvency"
        procedural_stage = "enforcement_insolvency"
        question_nature = "jurisdiction"
        requested_principle = (
            "Effect of Insolvency Resolution Plan approval under Section 31 IBC or Section 14 moratorium "
            "on pending arbitral/civil proceedings and undecided creditor claims."
        )
        concepts = ["IBC Section 31", "extinguishment of claims", "Section 14 moratorium"]
        distinctions = [
            "Pre-plan moratorium stay (Section 14) vs. post-approval permanent extinguishment (Section 31).",
        ]

    elif has_damages:
        legal_category = "remedies_damages"
        procedural_stage = "substantive"
        question_nature = "remedies"
        requested_principle = (
            "Quantification and proof of damages, genuine pre-estimate under Section 74 Contract Act, "
            "or delay/overhead computation formulae (Hudson, Emden, Eichleay)."
        )
        concepts = ["liquidated damages", "Section 74", "delay damages formulae"]

    elif has_interim:
        legal_category = "interim_relief"
        procedural_stage = "interim_stage"
        question_nature = "remedies"
        requested_principle = (
            "Scope of interim protective measures, asset security directions, and interlocutory criteria "
            "under Section 9 and Section 17 of the Arbitration Act."
        )
        concepts = ["Section 9 interim measures", "Section 17 security", "prima facie case"]
        distinctions = [
            "Pre-award interim preservation orders vs. final adjudication on merits.",
        ]

    elif has_appeal_proc:
        legal_category = "procedure_appeal"
        procedural_stage = "appellate_stage"
        question_nature = "procedure"
        requested_principle = (
            "Scope of appellate jurisdiction under Section 37 Arbitration Act / Section 13(1A) Commercial Courts Act, "
            "or procedural rules governing amendments and subsequent events under CPC."
        )
        concepts = ["appellate jurisdiction", "Section 37", "procedural rules"]
        distinctions = [
            "Limited appellate review under Section 37 vs. original Section 34 or Order VI Rule 17 trial procedure.",
        ]

    elif has_jurisdiction_gen and (
        "subject-matter jurisdiction" in low
        or "statutory tribunal" in low
        or "civil court" in low
        or "commercial court" in low
        or "res judicata" in low
        or not has_contract
    ):
        legal_category = "jurisdiction_arbitrability"
        procedural_stage = "pre_reference"
        question_nature = "jurisdiction"
        requested_principle = (
            "Subject-matter competence of statutory tribunals vs. Civil Courts or Commercial Courts."
        )
        concepts = ["subject-matter jurisdiction", "statutory exclusion", "want of jurisdiction"]
        if any(w in low for w in ("estoppel", "res judicata", "consent")):
            concepts.append("consent estoppel res judicata")

    elif has_contract:
        legal_category = "substantive_contract"
        procedural_stage = "substantive"
        question_nature = "substantive_law"
        requested_principle = (
            "Contractual construction, time as essence under Section 55, waiver under Section 63, "
            "or contra proferentem allocation of commercial liabilities."
        )
        concepts = ["contract interpretation", "time of essence", "contractual waiver"]

    elif has_fraud:
        # Fraud query WITHOUT arbitration keywords — do NOT assume arbitration!
        legal_category = "general_civil_commercial"
        procedural_stage = "general"
        question_nature = "substantive_law"
        requested_principle = "Legal standard governing fraud allegations in civil or commercial disputes."
        concepts = ["allegation of fraud", "evidentiary threshold"]
    else:
        legal_category = "general_civil_commercial"
        procedural_stage = "general"
        question_nature = "interpretation"
        requested_principle = f"Legal principles addressing: {cleaned}"
        concepts = []

    expanded_query = cleaned
    if expansion_terms:
        expanded_query = f"{cleaned} ({' '.join(expansion_terms)})"

    return LegalIssueProfile(
        original_query=cleaned,
        main_question=cleaned,
        legal_concepts=concepts,
        requested_principle=requested_principle,
        statutory_provisions=provisions,
        legal_category=legal_category,
        procedural_stage=procedural_stage,
        question_nature=question_nature,
        issue_distinctions=distinctions,
        expansion_terms=expansion_terms,
        expanded_query=expanded_query,
    )
