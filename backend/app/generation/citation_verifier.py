"""Deterministic citation validation and abstention enforcement."""

import uuid

from app.db.models.passage import Passage
from app.generation.compare_schemas import (
    CaseDetailsComparisonSection,
    ComparisonValidationResult,
    DifferenceItem,
    LLMCaseDetailsBlock,
    LLMCompareRawResponse,
    LLMDocumentPointsBlock,
    LLMDocumentTextBlock,
    OverallComparisonSection,
    PointsComparisonSection,
    SimilarityItem,
    TextComparisonSection,
    VerifiedCaseDetailsSide,
    VerifiedPointsSide,
    VerifiedTextSide,
)
from app.generation.schemas import (
    CitationValidationResult,
    EvidencePassage,
    LLMCitationCandidate,
    LLMRawAnswer,
    VerifiedCitation,
)

MIN_EXCERPT_NON_WS_CHARS = 10


def verify_single_citation(
    *,
    candidate: LLMCitationCandidate,
    evidence_by_id: dict[str, EvidencePassage],
    db_passages_by_id: dict[int, Passage],
    expected_document_id: uuid.UUID | None = None,
    required_prefix: str | None = None,
) -> tuple[VerifiedCitation | None, str | None]:
    """Deterministically verify one citation candidate against supplied evidence and PostgreSQL."""
    cid = candidate.citation_id.strip()
    if required_prefix is not None and not cid.startswith(required_prefix):
        return (
            None,
            f"Rejected citation '{cid}': expected {required_prefix}-prefixed evidence ID.",
        )

    evidence = evidence_by_id.get(cid)
    if evidence is None:
        return (None, f"Rejected fabricated citation_id '{cid}'.")

    if expected_document_id is not None and evidence.document_id != expected_document_id:
        return (
            None,
            f"Rejected citation '{cid}': belongs to document {evidence.document_id}, "
            f"expected {expected_document_id}.",
        )

    db_passage = db_passages_by_id.get(evidence.passage_id)
    if db_passage is None:
        return (
            None,
            f"Rejected citation '{cid}': passage_id={evidence.passage_id} missing in database.",
        )

    if expected_document_id is not None and db_passage.document_id != expected_document_id:
        return (
            None,
            f"Rejected citation '{cid}': database passage_id={db_passage.id} belongs to "
            f"{db_passage.document_id}, expected {expected_document_id}.",
        )

    db_pages = sorted({span.document_page.page_number for span in db_passage.page_spans})
    if not db_pages:
        return (
            None,
            f"Rejected citation '{cid}': no physical page spans found in database.",
        )

    if candidate.page_numbers is not None:
        if len(candidate.page_numbers) == 0:
            return (
                None,
                f"Rejected citation '{cid}': empty page_numbers list provided.",
            )
        allowed_pages = set(db_pages)
        invalid_pages = [p for p in candidate.page_numbers if p not in allowed_pages]
        if invalid_pages:
            return (
                None,
                f"Rejected citation '{cid}': fabricated page number(s) {invalid_pages} "
                f"not in authoritative pages {db_pages}.",
            )

    excerpt = candidate.supporting_excerpt.strip()
    non_ws_len = len("".join(excerpt.split()))
    if non_ws_len < MIN_EXCERPT_NON_WS_CHARS:
        return (
            None,
            f"Rejected citation '{cid}': supporting_excerpt too short ({non_ws_len} chars).",
        )

    if excerpt not in db_passage.content:
        return (
            None,
            f"Rejected citation '{cid}': supporting_excerpt is not an exact substring of "
            f"passage_id={db_passage.id}.",
        )

    db_doc = db_passage.document
    return (
        VerifiedCitation(
            citation_id=cid,
            passage_id=db_passage.id,
            document_id=db_doc.id,
            original_filename=db_doc.original_filename,
            court=db_doc.court_name,
            year=db_doc.year,
            physical_page_numbers=db_pages,
            supporting_excerpt=excerpt,
        ),
        None,
    )


def _verify_citation_list(
    *,
    candidates: list[LLMCitationCandidate],
    evidence_by_id: dict[str, EvidencePassage],
    db_passages_by_id: dict[int, Passage],
    document_a_id: uuid.UUID | None = None,
    document_b_id: uuid.UUID | None = None,
    required_side: str | None = None,
) -> tuple[list[VerifiedCitation], list[str]]:
    """Verify and deduplicate a list of citation candidates."""
    verified: list[VerifiedCitation] = []
    rejected: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    for candidate in candidates:
        cid = candidate.citation_id.strip()
        expected_doc_id: uuid.UUID | None = None
        required_prefix: str | None = None

        if required_side == "A":
            expected_doc_id = document_a_id
            required_prefix = "A"
        elif required_side == "B":
            expected_doc_id = document_b_id
            required_prefix = "B"
        elif document_a_id is not None and document_b_id is not None:
            if cid.startswith("A"):
                expected_doc_id = document_a_id
                required_prefix = "A"
            elif cid.startswith("B"):
                expected_doc_id = document_b_id
                required_prefix = "B"
            else:
                rejected.append(
                    f"Rejected citation '{cid}': comparison citations must use A* or B* IDs."
                )
                continue

        citation, reason = verify_single_citation(
            candidate=candidate,
            evidence_by_id=evidence_by_id,
            db_passages_by_id=db_passages_by_id,
            expected_document_id=expected_doc_id,
            required_prefix=required_prefix,
        )
        if citation is None:
            if reason:
                rejected.append(reason)
            continue

        dedup_key = (citation.citation_id, citation.supporting_excerpt)
        if dedup_key in seen_pairs:
            continue
        seen_pairs.add(dedup_key)
        verified.append(citation)

    return (verified, rejected)


def validate_and_ground_answer(
    *,
    raw_answer: LLMRawAnswer,
    evidence_by_id: dict[str, EvidencePassage],
    db_passages_by_id: dict[int, Passage],
) -> CitationValidationResult:
    """Validate LLM citations against supplied evidence and PostgreSQL passage records.

    Rejects fabricated citation IDs, fabricated page numbers, non-existent passages,
    and paraphrased/fabricated supporting excerpts. Forces abstention if no valid
    citations remain when the model attempted to answer.
    """
    if raw_answer.abstained:
        limitations = list(raw_answer.limitations)
        if not limitations:
            limitations.append("Insufficient supporting evidence in the retrieved passages.")
        return CitationValidationResult(
            abstained=True,
            answer=raw_answer.answer,
            key_points=[],
            reasoning_summary=raw_answer.reasoning_summary,
            citations=[],
            limitations=limitations,
            confidence="low",
            rejected_reasons=[],
        )

    verified_citations, rejected_reasons = _verify_citation_list(
        candidates=raw_answer.citations,
        evidence_by_id=evidence_by_id,
        db_passages_by_id=db_passages_by_id,
    )

    limitations = list(raw_answer.limitations)
    if rejected_reasons:
        limitations.append(
            f"Removed {len(rejected_reasons)} unverified citation claim(s) during deterministic validation."
        )

    # Enforce abstention if no valid supporting citations survive validation
    if not verified_citations:
        limitations.append(
            "Abstained because no citations passed deterministic verification against source passages."
        )
        return CitationValidationResult(
            abstained=True,
            answer=(
                "Insufficient verified evidence: the retrieved passages did not yield "
                "verifiable citations supporting an answer to this question."
            ),
            key_points=[],
            reasoning_summary="",
            citations=[],
            limitations=limitations,
            confidence="low",
            rejected_reasons=rejected_reasons,
        )

    return CitationValidationResult(
        abstained=False,
        answer=raw_answer.answer,
        key_points=raw_answer.key_points,
        reasoning_summary=raw_answer.reasoning_summary,
        citations=verified_citations,
        limitations=limitations,
        confidence=raw_answer.confidence,
        rejected_reasons=rejected_reasons,
    )


def validate_and_ground_comparison(
    *,
    raw: LLMCompareRawResponse,
    document_a_id: uuid.UUID,
    document_b_id: uuid.UUID,
    evidence_by_id: dict[str, EvidencePassage],
    db_passages_by_id: dict[int, Passage],
    case_details_summary: str,
) -> ComparisonValidationResult:
    """Deterministically validate all citations and document ownership across a comparison."""

    def _empty_result(
        *,
        limitations: list[str],
        rejected_reasons: list[str],
        overall_summary: str,
    ) -> ComparisonValidationResult:
        return ComparisonValidationResult(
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
            overall_comparison=OverallComparisonSection(summary=overall_summary, citations=[]),
            abstained=True,
            confidence="low",
            limitations=limitations,
            rejected_reasons=rejected_reasons,
        )

    if raw.abstained:
        lims = list(raw.limitations)
        if not lims:
            lims.append("Insufficient supporting evidence across both judgments for comparison.")
        return _empty_result(
            limitations=lims,
            rejected_reasons=[],
            overall_summary=raw.overall_comparison.summary.strip()
            or "Abstained due to insufficient verifiable evidence across both selected judgments.",
        )

    all_rejected: list[str] = []
    verified_a_ids: set[str] = set()
    verified_b_ids: set[str] = set()

    def _verify_side(candidates: list[LLMCitationCandidate], side: str) -> list[VerifiedCitation]:
        verified, rejected = _verify_citation_list(
            candidates=candidates,
            evidence_by_id=evidence_by_id,
            db_passages_by_id=db_passages_by_id,
            document_a_id=document_a_id,
            document_b_id=document_b_id,
            required_side=side,
        )
        all_rejected.extend(rejected)
        target_set = verified_a_ids if side == "A" else verified_b_ids
        for c in verified:
            target_set.add(c.citation_id)
        return verified

    def _validate_case_side(
        block: LLMCaseDetailsBlock, side: str, label: str
    ) -> VerifiedCaseDetailsSide:
        verified = _verify_side(block.citations, side)
        has_claim = bool(block.parties.strip() or block.procedural_posture.strip())
        if block.status == "not_stated" and not verified:
            return VerifiedCaseDetailsSide(status="not_stated")
        if not verified:
            if has_claim or block.status == "grounded":
                all_rejected.append(
                    f"Cleared unsupported case_details section for Judgment {label} (no verified {side} citations)."
                )
            return VerifiedCaseDetailsSide(status="not_stated")
        return VerifiedCaseDetailsSide(
            parties=block.parties.strip(),
            procedural_posture=block.procedural_posture.strip(),
            status="grounded",
            citations=verified,
        )

    def _validate_text_side(
        block: LLMDocumentTextBlock, side: str, section_name: str
    ) -> VerifiedTextSide:
        verified = _verify_side(block.citations, side)
        stmt = block.statement.strip()
        if block.status == "not_stated" and not verified:
            return VerifiedTextSide(status="not_stated")
        if not verified or not stmt:
            if stmt or block.status == "grounded":
                all_rejected.append(
                    f"Cleared unsupported {section_name} claim for Judgment {side} (no verified {side} citations)."
                )
            return VerifiedTextSide(status="not_stated")
        return VerifiedTextSide(statement=stmt, status="grounded", citations=verified)

    def _validate_points_side(
        block: LLMDocumentPointsBlock, side: str, section_name: str
    ) -> VerifiedPointsSide:
        verified = _verify_side(block.citations, side)
        cleaned_points = [p.strip() for p in block.points if p and p.strip()]
        if block.status == "not_stated" and not verified:
            return VerifiedPointsSide(status="not_stated")
        if not verified or not cleaned_points:
            if cleaned_points or block.status == "grounded":
                all_rejected.append(
                    f"Cleared unsupported {section_name} items for Judgment {side} (no verified {side} citations)."
                )
            return VerifiedPointsSide(status="not_stated")
        return VerifiedPointsSide(points=cleaned_points, status="grounded", citations=verified)

    case_details = CaseDetailsComparisonSection(
        summary=case_details_summary,
        judgment_a=_validate_case_side(raw.case_details_a, "A", "A"),
        judgment_b=_validate_case_side(raw.case_details_b, "B", "B"),
    )
    material_facts = TextComparisonSection(
        judgment_a=_validate_text_side(raw.material_facts_a, "A", "material_facts"),
        judgment_b=_validate_text_side(raw.material_facts_b, "B", "material_facts"),
    )
    legal_issues = PointsComparisonSection(
        judgment_a=_validate_points_side(raw.legal_issues_a, "A", "legal_issues"),
        judgment_b=_validate_points_side(raw.legal_issues_b, "B", "legal_issues"),
    )
    parties_arguments = TextComparisonSection(
        judgment_a=_validate_text_side(raw.parties_arguments_a, "A", "parties_arguments"),
        judgment_b=_validate_text_side(raw.parties_arguments_b, "B", "parties_arguments"),
    )
    court_reasoning = TextComparisonSection(
        judgment_a=_validate_text_side(raw.court_reasoning_a, "A", "court_reasoning"),
        judgment_b=_validate_text_side(raw.court_reasoning_b, "B", "court_reasoning"),
    )
    decision_and_outcome = TextComparisonSection(
        judgment_a=_validate_text_side(
            raw.decision_and_outcome_a, "A", "decision_and_outcome"
        ),
        judgment_b=_validate_text_side(
            raw.decision_and_outcome_b, "B", "decision_and_outcome"
        ),
    )
    statutes_and_sections = PointsComparisonSection(
        judgment_a=_validate_points_side(
            raw.statutes_and_sections_a, "A", "statutes_and_sections"
        ),
        judgment_b=_validate_points_side(
            raw.statutes_and_sections_b, "B", "statutes_and_sections"
        ),
    )

    verified_similarities: list[SimilarityItem] = []
    for sim in raw.similarities:
        point = sim.point.strip()
        if not point:
            continue
        ver_a = _verify_side(sim.citations_a, "A")
        ver_b = _verify_side(sim.citations_b, "B")
        if not ver_a or not ver_b:
            all_rejected.append(
                "Removed similarity claim lacking verified evidence from both Judgment A and Judgment B."
            )
            continue
        verified_similarities.append(
            SimilarityItem(point=point, citations_a=ver_a, citations_b=ver_b)
        )

    verified_differences: list[DifferenceItem] = []
    for diff in raw.differences:
        point = diff.point.strip()
        if not point:
            continue
        ver_a = _verify_side(diff.citations_a, "A")
        ver_b = _verify_side(diff.citations_b, "B")
        if diff.citations_a and not ver_a:
            all_rejected.append(
                "Removed difference claim whose Judgment A citations failed verification."
            )
            continue
        if diff.citations_b and not ver_b:
            all_rejected.append(
                "Removed difference claim whose Judgment B citations failed verification."
            )
            continue
        if not ver_a and not ver_b:
            all_rejected.append(
                "Removed difference claim lacking verified supporting citations."
            )
            continue
        verified_differences.append(
            DifferenceItem(
                dimension=diff.dimension.strip() or "Comparison point",
                point=point,
                citations_a=ver_a,
                citations_b=ver_b,
            )
        )

    overall_verified, overall_rejected = _verify_citation_list(
        candidates=raw.overall_comparison.citations,
        evidence_by_id=evidence_by_id,
        db_passages_by_id=db_passages_by_id,
        document_a_id=document_a_id,
        document_b_id=document_b_id,
    )
    all_rejected.extend(overall_rejected)
    for c in overall_verified:
        if c.citation_id.startswith("A"):
            verified_a_ids.add(c.citation_id)
        elif c.citation_id.startswith("B"):
            verified_b_ids.add(c.citation_id)

    overall_summary = raw.overall_comparison.summary.strip()
    if raw.overall_comparison.citations and not overall_verified:
        all_rejected.append(
            "Cleared overall_comparison summary because all of its citations failed verification."
        )
        overall_summary = ""

    limitations = list(raw.limitations)
    if all_rejected:
        limitations.append(
            f"Removed or cleared {len(all_rejected)} unverified comparison claim(s) or citation(s) during deterministic validation."
        )

    # Full abstention only when NEITHER judgment has verified supporting citations
    if not verified_a_ids and not verified_b_ids:
        limitations.append(
            "Abstained because verified supporting citations could not be established for Judgment A and Judgment B."
        )
        return _empty_result(
            limitations=limitations,
            rejected_reasons=all_rejected,
            overall_summary=(
                "Insufficient verified evidence: grounded supporting citations could not be "
                "established for Judgment A and Judgment B."
            ),
        )

    # Partial abstention: preserve independently verified findings on the verified side,
    # while withholding cross-judgment similarities/differences until both sides verify.
    if not verified_a_ids or not verified_b_ids:
        missing_side = "Judgment A" if not verified_a_ids else "Judgment B"
        verified_side = "Judgment B" if not verified_a_ids else "Judgment A"
        if verified_differences:
            all_rejected.append(
                f"Withheld {len(verified_differences)} difference claim(s) because {missing_side} lacked verified supporting citations."
            )
            verified_differences = []
        verified_similarities = []
        limitations.append(
            f"Partial abstention: verified findings are shown for {verified_side}, "
            f"but cross-judgment synthesis could not be established because {missing_side} lacked verified citations."
        )
        partial_summary = (
            f"Partial evidence-grounded summary: verified findings are preserved for {verified_side}; "
            f"cross-judgment comparison is abstained because {missing_side} lacked verified supporting citations."
        )
        return ComparisonValidationResult(
            case_details=case_details,
            material_facts=material_facts,
            legal_issues=legal_issues,
            parties_arguments=parties_arguments,
            court_reasoning=court_reasoning,
            decision_and_outcome=decision_and_outcome,
            statutes_and_sections=statutes_and_sections,
            similarities=verified_similarities,
            differences=verified_differences,
            overall_comparison=OverallComparisonSection(
                summary=partial_summary,
                citations=overall_verified,
            ),
            abstained=True,
            confidence="low",
            limitations=limitations,
            rejected_reasons=all_rejected,
        )

    return ComparisonValidationResult(
        case_details=case_details,
        material_facts=material_facts,
        legal_issues=legal_issues,
        parties_arguments=parties_arguments,
        court_reasoning=court_reasoning,
        decision_and_outcome=decision_and_outcome,
        statutes_and_sections=statutes_and_sections,
        similarities=verified_similarities,
        differences=verified_differences,
        overall_comparison=OverallComparisonSection(
            summary=overall_summary
            or "Comparison completed across verified sections above; see individual section limitations.",
            citations=overall_verified,
        ),
        abstained=False,
        confidence=raw.confidence,
        limitations=limitations,
        rejected_reasons=all_rejected,
    )
