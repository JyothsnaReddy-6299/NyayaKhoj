"""Deterministic citation validation and abstention enforcement."""

from app.db.models.passage import Passage
from app.generation.schemas import (
    CitationValidationResult,
    EvidencePassage,
    LLMRawAnswer,
    VerifiedCitation,
)

MIN_EXCERPT_NON_WS_CHARS = 10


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

    verified_citations: list[VerifiedCitation] = []
    rejected_reasons: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    for candidate in raw_answer.citations:
        cid = candidate.citation_id.strip()
        evidence = evidence_by_id.get(cid)
        if evidence is None:
            rejected_reasons.append(f"Rejected fabricated citation_id '{cid}'.")
            continue

        db_passage = db_passages_by_id.get(evidence.passage_id)
        if db_passage is None:
            rejected_reasons.append(
                f"Rejected citation '{cid}': passage_id={evidence.passage_id} missing in database."
            )
            continue

        db_pages = sorted({span.document_page.page_number for span in db_passage.page_spans})
        if not db_pages:
            rejected_reasons.append(
                f"Rejected citation '{cid}': no physical page spans found in database."
            )
            continue

        # Reject fabricated or empty page numbers if the LLM emitted page claims
        if candidate.page_numbers is not None:
            if len(candidate.page_numbers) == 0:
                rejected_reasons.append(
                    f"Rejected citation '{cid}': empty page_numbers list provided."
                )
                continue
            allowed_pages = set(db_pages)
            invalid_pages = [p for p in candidate.page_numbers if p not in allowed_pages]
            if invalid_pages:
                rejected_reasons.append(
                    f"Rejected citation '{cid}': fabricated page number(s) {invalid_pages} "
                    f"not in authoritative pages {db_pages}."
                )
                continue

        excerpt = candidate.supporting_excerpt.strip()
        non_ws_len = len("".join(excerpt.split()))
        if non_ws_len < MIN_EXCERPT_NON_WS_CHARS:
            rejected_reasons.append(
                f"Rejected citation '{cid}': supporting_excerpt too short ({non_ws_len} chars)."
            )
            continue

        if excerpt not in db_passage.content:
            rejected_reasons.append(
                f"Rejected citation '{cid}': supporting_excerpt is not an exact substring of passage_id={db_passage.id}."
            )
            continue

        dedup_key = (cid, excerpt)
        if dedup_key in seen_pairs:
            continue
        seen_pairs.add(dedup_key)

        db_doc = db_passage.document
        verified_citations.append(
            VerifiedCitation(
                citation_id=cid,
                passage_id=db_passage.id,
                document_id=db_doc.id,
                original_filename=db_doc.original_filename,
                court=db_doc.court_name,
                year=db_doc.year,
                physical_page_numbers=db_pages,
                supporting_excerpt=excerpt,
            )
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
