"""Deterministic post-retrieval legal evidence relevance classifier with provenance safeguards."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from enum import Enum

from app.retrieval.issue_analyzer import LegalIssueProfile


class EvidenceRelevanceLabel(str, Enum):
    """Five-way classification separating direct authority from statutory and tangential context."""

    DIRECTLY_RELEVANT = "DIRECTLY_RELEVANT"
    INDIRECTLY_RELEVANT = "INDIRECTLY_RELEVANT"
    STATUTORY_CONTEXT = "STATUTORY_CONTEXT"
    RELATED_DIFFERENT_ISSUE = "RELATED_DIFFERENT_ISSUE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class EvidenceFunction(str, Enum):
    """Functional role of a passage inside a judgment, distinct from issue relevance."""

    LEGAL_PRINCIPLE = "LEGAL_PRINCIPLE"
    FACTUAL_BACKGROUND = "FACTUAL_BACKGROUND"
    PROCEDURAL_HISTORY = "PROCEDURAL_HISTORY"
    JUDICIAL_REASONING = "JUDICIAL_REASONING"
    STATUTORY_TEXT = "STATUTORY_TEXT"
    PARTY_SUBMISSION = "PARTY_SUBMISSION"
    CASE_OUTCOME = "CASE_OUTCOME"
    OTHER = "OTHER"


StatementType = str  # judicial_holding | judicial_observation | statutory_quotation | counsel_submission | consent_order | factual_background

_JUDICIAL_HOLDING_RE = re.compile(
    r"(?:\bheld\s*:|\bwe\s+hold\b|\bthis\s+court\s+(?:holds|held|is\s+of\s+the\s+(?:opinion|view))\b|"
    r"\bit\s+is\s+(?:well[\s\-]+)?settled\b|\blaw\s+is\s+(?:well[\s\-]+)?settled\b|"
    r"\bin\s+(?:our|my)\s+(?:opinion|view|judgment)\b|\bfor\s+the\s+reasons\s+(?:aforesaid|above)\b|"
    r"\bappeal(?:s)?\s+(?:is|are|fails?\s+and\s+is)\s+(?:allowed|dismissed)\b|"
    r"\btherefore,\s+(?:the|we)\b|\[para\s*\d+\]|"
    r"\b(?:does|do)\s+not\s+persuade\s+me\b|\bmust\s+be\s+distinguished\s+from\b|"
    r"\bneither\s+estoppel\s+nor\s+res\s+judicata\b|\bestoppel\s+nor\s+res\s+judicata\b|"
    r"\bwant\s+of\s+jurisdiction\b|\boperate(?:s)?\s+in\s+rem\b|"
    r"\bwhole\s+proceeding\s+(?:is|becomes)\s+(?:coram\s+non\s+judice|void|without\s+jurisdiction)\b)",
    re.IGNORECASE,
)
_JUDICIAL_OBS_RE = re.compile(
    r"(?:\bobserved\b|\bit\s+is\s+clear\b|\bperusal\s+of\b|\btribunal\s+held\b|"
    r"\bsupreme\s+court\s+held\b|\brelied\s+on\b|\bas\s+explained\s+in\b|"
    r"\bnotes?\s+that\b|\bas\s+noted\s+above\b|\bconclude(?:s)?\s+that\b)",
    re.IGNORECASE,
)
_COUNSEL_SUBMISSION_RE = re.compile(
    r"(?:\blearned\s+(?:senior\s+)?counsel\b|\bsent\s+an?\s+e-?mail\b|\brequesting\s+deferment\b|"
    r"\b(?:appellant|petitioner|respondent|counsel)\s+(?:submits?|submitted|contends?|contended|argues?|argued|urges?|urged|claims?|claimed)\b|"
    r"\bit\s+(?:is|was)\s+(?:submitted|contended|argued|urged)\s+that\b|"
    r"\bthe\s+plea\s+(?:of|is)\s+taken\b)",
    re.IGNORECASE,
)
_CONSENT_ORDER_RE = re.compile(
    r"(?:\blearned\s+counsels?\s+also\s+state,\s*they\s+agree\b|\bby\s+consent\b|"
    r"\bparties\s+shall\s+not\s+be\s+entitled\s+to\s+raise\b|"
    r"\bbarred\s+by\s+the\s+order\s+of\s+reference\b|\bwith\s+the\s+consent\s+of\b)",
    re.IGNORECASE,
)
_STATUTORY_QUOTATION_RE = re.compile(
    r"(?:\breads\s+as\s+follows\b|\bexplanation\s*[12]?\s*[.:—\-]+|\bsection\s+\d+(?:\([^)]+\))*\s+provides\b|"
    r"\bfor\s+the\s+avoidance\s+of\s+(?:any\s+)?doubt\b|\bunless\s+otherwise\s+agreed\s+by\s+the\s+parties\b|"
    r"\bxxx\s+xxx\s+xxx\b|\bin\s+conflict\s+with\s+the\s+public\s+policy\s+of\s+india,\s*only\s+if\b|"
    r"\bsuch\s+obligation\s+arises\s+from\s+contract,\s+the\s+court\s+shall\s+be\s+guided\b)",
    re.IGNORECASE,
)

# Section 34/48 award setting-aside indicators
_SEC34_AWARD_FRAUD_RE = re.compile(
    r"(?:\binduced\s+or\s+affected\s+by\s+fraud\s+or\s+corruption\b|"
    r"\bapplication\s+for\s+setting\s+aside\s+(?:arbitral\s+)?award\b|"
    r"\bsection\s+34\s*\(2\)\s*\(b\)|\bexplanation\s+[12]\s+to\s+section\s+34\b|"
    r"\bpatent\s+illegality\s+appearing\s+on\s+the\s+face\s+of\s+the\s+award\b|"
    r"\bcondition(?:s)?\s+for\s+enforcement\s+of\s+foreign\s+awards\b)",
    re.IGNORECASE,
)

# Pre-reference arbitrability + fraud judicial doctrine markers
_ARBITRABILITY_FRAUD_DOCTRINE_RE = re.compile(
    r"(?:\bserious\s+(?:allegations?\s+of\s+)?fraud\b|\bsimple\s+fraud\b|\bordinary\s+fraud\b|"
    r"\bayyasamy\b|\brashid\s+raza\b|\bavitel\b|\bvidya\s+drolia\b|\bbooz\s+allen\b|"
    r"\barbitrabilit\w*\s+of\s+fraud\b|"
    r"\b(?:whether|when)\s+.*fraud.*(?:non[\s\-]?arbitrable|arbitrable|refer(?:red)?\s+to\s+arbitration)\b)",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "which",
        "where",
        "how",
        "does",
        "have",
        "has",
        "had",
        "been",
        "under",
        "with",
        "from",
        "that",
        "this",
        "into",
        "their",
        "they",
        "were",
        "will",
        "would",
        "can",
        "could",
        "indian",
        "courts",
        "court",
        "parties",
        "party",
        "dispute",
        "disputes",
        "established",
        "principles",
        "determining",
        "whether",
        "affecting",
        "affect",
        "ground",
        "grounds",
        "against",
        "between",
        "under",
        "over",
    }
)

_CONCEPT_STOPWORDS = _STOPWORDS | frozenset(
    {
        "section",
        "sections",
        "act",
        "acts",
        "code",
        "rule",
        "rules",
        "order",
        "clause",
        "clauses",
        "provision",
        "provisions",
        "statute",
        "statutory",
        "india",
        "legal",
        "law",
        "general",
        "commercial",
        "contract",
        "time",
        "issue",
        "principle",
        "standard",
        "scope",
        "1963",
        "1996",
        "1872",
        "2015",
        "2016",
        "1908",
        "1970",
        "1940",
    }
)

_PROCEDURAL_HISTORY_RE = re.compile(
    r"(?:\bcivil\s+appeal\b|\bsuit\s+(?:was\s+)?filed\b|\bpetition\s+(?:was\s+)?filed\b|"
    r"\bimpugned\s+(?:order|judgment)\b|\bleave\s+granted\b|\bframe(?:d)?\s+the\s+(?:following\s+)?issue\b|"
    r"\bquestion(?:s)?\s+(?:for\s+consideration|arise)\b|\bon\s+[A-Z][a-z]+\s+\d{1,2},\s+\d{4}\b|"
    r"\bwhether\s+the\s+(?:interpretation|appellant|respondent|claim)\b)",
    re.IGNORECASE,
)

_CASE_OUTCOME_RE = re.compile(
    r"(?:\bappeal(?:s)?\s+(?:is|are|fails?\s+and\s+is)\s+(?:allowed|dismissed)\b|"
    r"\bpetition\s+(?:is|are)\s+(?:allowed|dismissed|disposed\s+of)\b|"
    r"\border\s+passed\s+by\s+the\s+learned\s+(?:judge|arbitrator)\s+is\s+set\s+aside\b|"
    r"\bwe\s+see\s+no\s+reason\s+to\s+interfere\b)",
    re.IGNORECASE,
)

_GENERAL_PRINCIPLE_RE = re.compile(
    r"(?:\bit\s+is\s+(?:well[\s\-]+)?settled\b|\bheld\s*:|\brule\s+of\b|\bdoctrine\b|"
    r"\btest\s+(?:is|to)\b|\bmust\s+be\s+distinguished\b|\bestoppel\s+nor\s+res\s+judicata\b|"
    r"\bcannot\s+(?:confer|be\s+given\s+effect)\b|\bprinciple(?:s)?\s+(?:emerge|of)\b|"
    r"\bfor\s+the\s+reasons\s+(?:aforesaid|above)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClassifiedEvidence:
    """Post-retrieval relevance classification preserving unaltered passage & provenance."""

    passage_id: int
    document_id: uuid.UUID
    physical_page_numbers: list[int]
    passage_text: str
    classification: EvidenceRelevanceLabel
    statement_type: StatementType
    justification: str
    relevant_issue_identified: str
    evidence_function: EvidenceFunction = EvidenceFunction.OTHER
    provides_judgment_context: bool = False
    context_for_passage_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "passage_id": self.passage_id,
            "document_id": str(self.document_id),
            "physical_page_numbers": self.physical_page_numbers,
            "classification": self.classification.value,
            "evidence_function": self.evidence_function.value,
            "provides_judgment_context": self.provides_judgment_context,
            "context_for_passage_ids": self.context_for_passage_ids,
            "statement_type": self.statement_type,
            "justification": self.justification,
            "relevant_issue_identified": self.relevant_issue_identified,
        }


def detect_statement_type(passage_text: str) -> StatementType:
    """Distinguish judicial holdings/observations from statutory quotes, counsel arguments, and consent orders."""
    has_consent = bool(_CONSENT_ORDER_RE.search(passage_text))
    has_holding = bool(_JUDICIAL_HOLDING_RE.search(passage_text))
    has_obs = bool(_JUDICIAL_OBS_RE.search(passage_text))
    has_counsel = bool(_COUNSEL_SUBMISSION_RE.search(passage_text))
    has_statute_quote = bool(_STATUTORY_QUOTATION_RE.search(passage_text))

    if has_consent and not has_holding:
        return "consent_order"
    if has_counsel and not has_holding and not has_obs:
        return "counsel_submission"
    if re.search(r"\bsent\s+an?\s+e-?mail\b|\bas\s+matters\s+involving\s+fraud\s+are\s+not\s+arbitrable\b", passage_text, re.IGNORECASE) and not _ARBITRABILITY_FRAUD_DOCTRINE_RE.search(passage_text):
        return "counsel_submission"
    if has_statute_quote and not has_holding:
        return "statutory_quotation"
    if has_holding:
        return "judicial_holding"
    if has_obs:
        return "judicial_observation"
    if has_statute_quote:
        return "statutory_quotation"
    return "factual_background"


def detect_evidence_function(
    passage_text: str,
    statement_type: StatementType,
) -> EvidenceFunction:
    """Determine the structural/argumentative function of a passage independently from issue relevance."""
    if statement_type == "statutory_quotation":
        return EvidenceFunction.STATUTORY_TEXT
    if statement_type == "counsel_submission":
        return EvidenceFunction.PARTY_SUBMISSION
    if statement_type == "consent_order":
        return EvidenceFunction.CASE_OUTCOME
    if statement_type == "judicial_holding":
        if _GENERAL_PRINCIPLE_RE.search(passage_text):
            return EvidenceFunction.LEGAL_PRINCIPLE
        if _CASE_OUTCOME_RE.search(passage_text):
            return EvidenceFunction.CASE_OUTCOME
        return EvidenceFunction.JUDICIAL_REASONING
    if statement_type == "judicial_observation":
        if _CASE_OUTCOME_RE.search(passage_text):
            return EvidenceFunction.CASE_OUTCOME
        return EvidenceFunction.JUDICIAL_REASONING
    if _PROCEDURAL_HISTORY_RE.search(passage_text):
        return EvidenceFunction.PROCEDURAL_HISTORY
    if len(passage_text.strip()) >= 40:
        return EvidenceFunction.FACTUAL_BACKGROUND
    return EvidenceFunction.OTHER


def _query_content_tokens(query: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", query.lower())
        if tok not in _STOPWORDS
    }


def _concept_content_tokens(concepts: list[str]) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", " ".join(concepts).lower())
        if tok not in _CONCEPT_STOPWORDS
    }


def _identify_passage_issue(passage_text: str) -> str:
    low = passage_text.lower()
    if _SEC34_AWARD_FRAUD_RE.search(passage_text):
        return "Post-award setting aside or enforcement challenge under Section 34 / Section 48"
    if re.search(r"\bspecific\s+relief\s+act|specific\s+performance|section\s+41\(ha\)|section\s+14\(d\)|sections?\s+20a\s+and\s+41\(ha\)\b", low):
        return "Specific performance & infrastructure injunction bar under Specific Relief Act"
    if re.search(r"\bbank\s+guarantee|irretrievable\s+injustice|special\s+equities\b", low):
        return "Bank guarantee invocation & injunctive relief exceptions"
    if re.search(r"\bsection\s+12\(5\)|perkins|unilateral|section\s+11\(6\)\b", low):
        return "Arbitrator eligibility & appointment under Section 11(6) / Section 12(5)"
    if re.search(r"\bsection\s+34\(3\)|but\s+not\s+thereafter|limitation\s+act\b", low):
        return "Statutory limitation under Section 34(3)"
    if re.search(r"\binsolvency\s+and\s+bankruptcy|resolution\s+plan|section\s+31\b", low):
        return "IBC resolution plan extinguishment & arbitral claim survival"
    if re.search(r"\bsection\s+74\b|liquidated\s+damages|genuine\s+pre-estimate|hudson|emden|eichleay\b", low):
        return "Contractual damages & compensation quantification"
    if re.search(r"\bsection\s+17\b|\bsection\s+9\b", low):
        return "Interim protective measures under Section 9 / Section 17"
    if re.search(r"\bsection\s+37\b|commercial\s+courts\s+act|order\s+6,?\s*rule\s+17|subsequent\s+events\b", low):
        return "Appellate jurisdiction & civil procedure"
    if re.search(r"\bsection\s+55\b|time\s+was\s+of\s+the\s+essence|contra\s+proferentem|section\s+63\b", low):
        return "Contractual performance, time of essence & waiver"
    if re.search(r"\b(?:want\s+of\s+jurisdiction|subject[\s\-]?matter\s+jurisdiction|estoppel\s+nor\s+res\s+judicata|operate\s+in\s+rem)\b", low):
        return "Subject-matter jurisdiction & statutory exclusion"
    return "General commercial / arbitration context"


def _issue_domain_tag(passage_issue: str) -> str:
    if "Section 34 / Section 48" in passage_issue:
        return "award_challenge"
    if "Specific performance" in passage_issue:
        return "specific_performance"
    if "Bank guarantee" in passage_issue:
        return "bank_guarantee"
    if "Arbitrator eligibility" in passage_issue:
        return "arbitrator_appointment"
    if "Statutory limitation" in passage_issue:
        return "limitation"
    if "IBC resolution" in passage_issue:
        return "insolvency"
    if "Contractual damages" in passage_issue:
        return "remedies_damages"
    if "Interim protective" in passage_issue:
        return "interim_relief"
    if "Appellate jurisdiction" in passage_issue:
        return "procedure_appeal"
    if "Contractual performance" in passage_issue:
        return "substantive_contract"
    if "Subject-matter jurisdiction" in passage_issue:
        return "jurisdiction_arbitrability"
    return "general"


def _domain_conflicts_with_issue(
    passage_issue: str,
    issue_profile: LegalIssueProfile,
    passage_low: str,
) -> bool:
    """Prevent off-topic specialized passages from being promoted to DIRECTLY_RELEVANT via generic words."""
    domain = _issue_domain_tag(passage_issue)
    if domain == "general":
        return False

    cat = issue_profile.legal_category
    if cat == "specific_performance":
        if domain in ("limitation", "bank_guarantee", "award_challenge", "insolvency", "remedies_damages"):
            return not bool(
                re.search(
                    r"\bspecific\s+(?:performance|relief)|determinable|41\(ha\)|20a|14\(d\)\b",
                    passage_low,
                )
            )
    elif cat == "limitation":
        if domain in ("bank_guarantee", "specific_performance", "insolvency", "remedies_damages", "award_challenge"):
            return not bool(
                re.search(
                    r"\blimitation|condon|section\s+34\(3\)|time[\s\-]?barred|amendment|delay\b",
                    passage_low,
                )
            )
    elif cat == "jurisdiction_arbitrability":
        if domain in ("limitation", "bank_guarantee", "remedies_damages", "substantive_contract"):
            return not bool(
                re.search(
                    r"\bjurisdiction|arbitrab|non[\s\-]?arbitrable|section\s+8\b|section\s+11|section\s+12\(5\)|estoppel|res\s+judicata\b",
                    passage_low,
                )
            )
    elif cat == "substantive_contract":
        if domain in ("bank_guarantee", "arbitrator_appointment", "insolvency", "limitation"):
            return not bool(
                re.search(
                    r"\bcontra\s+proferentem|section\s+63|section\s+55|waiver\b",
                    passage_low,
                )
            )
    elif cat == "award_challenge":
        if domain in ("bank_guarantee", "specific_performance", "insolvency"):
            return not bool(
                re.search(r"\bsection\s+34|patent\s+illegality|public\s+policy\b", passage_low)
            )
    elif cat == "interim_relief":
        is_bg_query = "unconditional bank guarantee" in issue_profile.legal_concepts
        if is_bg_query and domain in ("limitation", "award_challenge", "specific_performance"):
            return not bool(
                re.search(r"\bbank\s+guarantee|irretrievable\s+injustice|special\s+equities\b", passage_low)
            )
    return False


def classify_passage_evidence(
    *,
    passage_id: int,
    document_id: uuid.UUID,
    physical_page_numbers: list[int],
    passage_text: str,
    issue_profile: LegalIssueProfile,
) -> ClassifiedEvidence:
    """Deterministically classify how a retrieved passage relates to the user's legal issue."""
    low = passage_text.lower()
    statement_type = detect_statement_type(passage_text)
    ev_func = detect_evidence_function(passage_text, statement_type)
    passage_issue = _identify_passage_issue(passage_text)
    query_tokens = _query_content_tokens(issue_profile.original_query)
    matched_tokens = {
        tok for tok in query_tokens if re.search(rf"\b{re.escape(tok)}\b", low)
    }
    matched_provisions = [
        prov for prov in issue_profile.statutory_provisions if prov.lower() in low
    ]

    def _result(
        classification: EvidenceRelevanceLabel,
        justification: str,
        *,
        fn_override: EvidenceFunction | None = None,
    ) -> ClassifiedEvidence:
        return ClassifiedEvidence(
            passage_id=passage_id,
            document_id=document_id,
            physical_page_numbers=physical_page_numbers,
            passage_text=passage_text,
            classification=classification,
            statement_type=statement_type,
            justification=justification,
            relevant_issue_identified=passage_issue,
            evidence_function=fn_override or ev_func,
        )

    # --- Safeguard 1: Pre-reference arbitrability + fraud queries ---
    if (
        issue_profile.legal_category == "jurisdiction_arbitrability"
        and "arbitrability of fraud" in issue_profile.legal_concepts
    ):
        has_doctrine = bool(_ARBITRABILITY_FRAUD_DOCTRINE_RE.search(passage_text))
        has_fraud = bool(re.search(r"\bfraud(?:ulent)?\b", low))
        has_arb_ref = bool(
            re.search(r"\b(?:arbitrabilit|non[\s\-]?arbitrable|refer(?:red)?\s+to\s+arbitration|arbitrat)\b", low)
        )
        has_sec34_focus = bool(_SEC34_AWARD_FRAUD_RE.search(passage_text))
        has_bg = bool(re.search(r"\bbank\s+guarantee|irretrievable\s+injustice\b", low))

        # Check explicit judicial reasoning on arbitrability of fraud first (even if Section 34 also mentioned)
        if has_doctrine and statement_type in ("judicial_holding", "judicial_observation"):
            return _result(
                EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
                "Judicial text directly articulates principles on arbitrability of fraud allegations.",
            )

        # Counsel submissions / emails asserting non-arbitrability must NEVER be treated as established law
        if statement_type == "counsel_submission":
            return _result(
                EvidenceRelevanceLabel.INDIRECTLY_RELEVANT
                if (has_fraud and has_arb_ref)
                else EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE,
                "Records a party/counsel assertion rather than an established judicial holding on arbitrability.",
                fn_override=EvidenceFunction.PARTY_SUBMISSION,
            )

        # Consent order barring fraud pleas before arbitrator does not state a general arbitrability test
        if statement_type == "consent_order":
            return _result(
                EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE,
                "Reflects a party-specific consent order excluding fraud pleas before the arbitrator, "
                "not a general judicial test for arbitrability.",
            )

        # Section 34(2)(b)(ii) / Section 48 post-award fraud language must NOT be treated as pre-reference arbitrability
        if has_sec34_focus:
            if statement_type == "statutory_quotation" or (
                statement_type != "judicial_holding" and "reads as follows" in low
            ):
                return _result(
                    EvidenceRelevanceLabel.STATUTORY_CONTEXT,
                    "Quotes/explains Section 34(2)(b)(ii) / Section 48 setting-aside grounds (award induced by fraud); "
                    "statutory context for awards, not pre-reference arbitrability.",
                    fn_override=EvidenceFunction.STATUTORY_TEXT,
                )
            return _result(
                EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE,
                "Discusses setting aside an arbitral award under Section 34 for fraud/corruption, "
                "not pre-reference arbitrability of contractual fraud.",
            )

        if has_bg:
            return _result(
                EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE,
                "Addresses egregious fraud for bank-guarantee injunctions rather than arbitrability of contractual disputes.",
            )

        if has_fraud and has_arb_ref:
            return _result(
                EvidenceRelevanceLabel.INDIRECTLY_RELEVANT,
                "Mentions fraud alongside arbitration procedure/disqualification without stating the arbitrability test.",
            )

        return _result(
            EvidenceRelevanceLabel.INSUFFICIENT_EVIDENCE
            if not matched_tokens
            else EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE,
            "Does not establish principles on arbitrability of contractual fraud allegations.",
        )

    # --- Safeguard 2: Bank-guarantee fraud vs. Section 34 fraud ---
    if "unconditional bank guarantee" in issue_profile.legal_concepts:
        has_bg_terms = bool(re.search(r"\bbank\s+guarantee|irretrievable\s+injustice|special\s+equities\b", low))
        if has_bg_terms and statement_type not in ("counsel_submission", "consent_order", "statutory_quotation"):
            return _result(
                EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
                "Directly addresses unconditional bank-guarantee fraud/injunction exceptions.",
            )
        if _SEC34_AWARD_FRAUD_RE.search(passage_text):
            return _result(
                EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE,
                "Addresses Section 34 award setting-aside rather than bank-guarantee injunction exceptions.",
            )

    # --- General issue-aware & procedural-stage classification ---
    if statement_type == "statutory_quotation" and (matched_provisions or len(matched_tokens) >= 2):
        return _result(
            EvidenceRelevanceLabel.STATUTORY_CONTEXT,
            f"Reproduces statutory language relevant to {passage_issue.lower()} without standalone judicial resolution.",
            fn_override=EvidenceFunction.STATUTORY_TEXT,
        )

    # Detect explicit stage mismatch (e.g. pre_reference query vs pure post_award_challenge Section 34 text)
    if (
        issue_profile.procedural_stage == "pre_reference"
        and _SEC34_AWARD_FRAUD_RE.search(passage_text)
        and not any(
            k in low for k in ("section 11", "section 12", "unilateral", "arbitrability", "subject-matter jurisdiction")
        )
    ):
        return _result(
            EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE,
            "Addresses post-award Section 34 review rather than the queried pre-reference threshold issue.",
        )

    concept_tokens = _concept_content_tokens(issue_profile.legal_concepts)
    concept_hits = sum(1 for tok in concept_tokens if re.search(rf"\b{re.escape(tok)}\b", low))
    token_ratio = len(matched_tokens) / max(1, len(query_tokens))
    conflicts_with_issue = _domain_conflicts_with_issue(passage_issue, issue_profile, low)

    if statement_type in ("counsel_submission", "consent_order"):
        label = (
            EvidenceRelevanceLabel.INDIRECTLY_RELEVANT
            if ((len(matched_tokens) >= 2 or concept_hits >= 1) and not conflicts_with_issue)
            else EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE
        )
        return _result(
            label,
            f"Captures {statement_type.replace('_', ' ')} touching query terms rather than an independent judicial holding.",
        )

    # Strict cross-domain check prevents off-issue judgments matching generic words ("1963", "section")
    # from inflating into DIRECTLY_RELEVANT
    if conflicts_with_issue:
        return _result(
            EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE,
            f"Addresses a distinct legal issue ({passage_issue}) outside the queried legal focus.",
        )

    if statement_type in ("judicial_holding", "judicial_observation") and (
        (concept_hits >= 2 and (token_ratio >= 0.18 or len(matched_tokens) >= 3 or bool(matched_provisions)))
        or (bool(matched_provisions) and (token_ratio >= 0.22 or len(matched_tokens) >= 3))
        or (concept_hits >= 1 and (token_ratio >= 0.25 or len(matched_tokens) >= 4))
        or token_ratio >= 0.42
    ):
        return _result(
            EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            f"Judicial {statement_type.replace('_', ' ')} aligns with core query concepts/provisions ({passage_issue}).",
        )

    # Do NOT blindly demote factual/procedural passages that share domain concepts or query terms
    if len(matched_tokens) >= 2 or concept_hits >= 1 or matched_provisions:
        return _result(
            EvidenceRelevanceLabel.INDIRECTLY_RELEVANT,
            f"Provides supporting {ev_func.value.lower().replace('_', ' ')} context ({passage_issue}).",
        )

    return _result(
        EvidenceRelevanceLabel.INSUFFICIENT_EVIDENCE,
        "Insufficient alignment with the legal issue or statutory test requested.",
    )


def calibrate_judgment_evidence_context(
    classified_items: list[ClassifiedEvidence],
    *,
    issue_profile: LegalIssueProfile,
) -> list[ClassifiedEvidence]:
    """Calibrate passage classifications using retrieved passages from the same judgment.

    - Preserves unaltered passage text and page numbers.
    - Marks contextual passages (FACTUAL_BACKGROUND, PROCEDURAL_HISTORY, JUDICIAL_REASONING,
      STATUTORY_TEXT, CASE_OUTCOME) belonging to judgments that already contain DIRECTLY_RELEVANT
      holdings/reasoning in the candidate pool.
    - Never promotes PARTY_SUBMISSION or consent_order passages, and never upgrades factual/background
      passages to DIRECTLY_RELEVANT solely from co-occurrence in the same judgment.
    """
    direct_pids_by_doc: dict[uuid.UUID, list[int]] = {}
    for item in classified_items:
        if (
            item.classification == EvidenceRelevanceLabel.DIRECTLY_RELEVANT
            and item.evidence_function != EvidenceFunction.PARTY_SUBMISSION
            and item.statement_type not in ("counsel_submission", "consent_order")
        ):
            direct_pids_by_doc.setdefault(item.document_id, []).append(item.passage_id)

    if not direct_pids_by_doc:
        return classified_items

    query_tokens = _query_content_tokens(issue_profile.original_query)
    calibrated: list[ClassifiedEvidence] = []
    for item in classified_items:
        direct_pids = direct_pids_by_doc.get(item.document_id)
        if not direct_pids or item.classification == EvidenceRelevanceLabel.DIRECTLY_RELEVANT:
            calibrated.append(item)
            continue

        # Never promote counsel submissions / consent orders into supporting authority
        if (
            item.evidence_function == EvidenceFunction.PARTY_SUBMISSION
            or item.statement_type in ("counsel_submission", "consent_order")
        ):
            calibrated.append(item)
            continue

        low = item.passage_text.lower()
        conflicts = _domain_conflicts_with_issue(item.relevant_issue_identified, issue_profile, low)
        if conflicts:
            calibrated.append(item)
            continue

        # Contextual functions from a judgment that already has directly relevant authority
        if item.evidence_function in (
            EvidenceFunction.FACTUAL_BACKGROUND,
            EvidenceFunction.PROCEDURAL_HISTORY,
            EvidenceFunction.JUDICIAL_REASONING,
            EvidenceFunction.STATUTORY_TEXT,
            EvidenceFunction.CASE_OUTCOME,
            EvidenceFunction.LEGAL_PRINCIPLE,
        ):
            has_term_link = any(re.search(rf"\b{re.escape(tok)}\b", low) for tok in query_tokens)
            if item.classification == EvidenceRelevanceLabel.STATUTORY_CONTEXT:
                calibrated.append(
                    ClassifiedEvidence(
                        passage_id=item.passage_id,
                        document_id=item.document_id,
                        physical_page_numbers=item.physical_page_numbers,
                        passage_text=item.passage_text,
                        classification=EvidenceRelevanceLabel.STATUTORY_CONTEXT,
                        statement_type=item.statement_type,
                        justification=(
                            f"{item.justification} Also supports directly relevant reasoning in the same judgment "
                            f"(passage(s) {', '.join(str(p) for p in direct_pids[:3])})."
                        ),
                        relevant_issue_identified=item.relevant_issue_identified,
                        evidence_function=item.evidence_function,
                        provides_judgment_context=True,
                        context_for_passage_ids=list(direct_pids),
                    )
                )
                continue

            if item.classification in (
                EvidenceRelevanceLabel.INDIRECTLY_RELEVANT,
                EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE,
            ) and (has_term_link or item.classification == EvidenceRelevanceLabel.INDIRECTLY_RELEVANT):
                calibrated.append(
                    ClassifiedEvidence(
                        passage_id=item.passage_id,
                        document_id=item.document_id,
                        physical_page_numbers=item.physical_page_numbers,
                        passage_text=item.passage_text,
                        classification=EvidenceRelevanceLabel.INDIRECTLY_RELEVANT,
                        statement_type=item.statement_type,
                        justification=(
                            f"Provides {item.evidence_function.value.lower().replace('_', ' ')} context for directly "
                            f"relevant reasoning in the same judgment (passage(s) {', '.join(str(p) for p in direct_pids[:3])})."
                        ),
                        relevant_issue_identified=item.relevant_issue_identified,
                        evidence_function=item.evidence_function,
                        provides_judgment_context=True,
                        context_for_passage_ids=list(direct_pids),
                    )
                )
                continue

        calibrated.append(item)
    return calibrated
