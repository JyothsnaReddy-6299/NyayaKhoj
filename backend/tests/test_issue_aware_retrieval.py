"""Tests for legal issue identification, 5-class evidence classification, diversity reranking, and QA safeguards."""

from __future__ import annotations

import uuid
from contextlib import nullcontext
from types import SimpleNamespace

from app.core.config import Settings
from app.db.models.document import Document
from app.db.models.document_page import DocumentPage
from app.db.models.enums import CommercialStatus, DocumentType, PageExtractionStatus
from app.db.models.passage import Passage
from app.db.models.passage_page_span import PassagePageSpan
from app.generation.prompt_builder import build_qa_messages, estimate_messages_tokens
from app.generation.qa_service import QAService
from app.generation.schemas import LLMCitationCandidate, LLMRawAnswer
from app.retrieval.evidence_classifier import (
    EvidenceFunction,
    EvidenceRelevanceLabel,
    calibrate_judgment_evidence_context,
    classify_passage_evidence,
    detect_statement_type,
)
from app.retrieval.hybrid_retriever import select_diverse_evidence
from app.retrieval.issue_analyzer import analyze_legal_issue
from app.retrieval.schemas import RetrievalResponseData, RetrievalResultItem


def test_issue_analyzer_distinguishes_fraud_contexts_and_non_arbitration_queries() -> None:
    # 1. Pre-reference arbitrability + fraud
    q_arb = (
        "What principles have Indian courts established for determining whether a contractual "
        "dispute can be referred to arbitration when one party alleges fraud?"
    )
    prof_arb = analyze_legal_issue(q_arb)
    assert prof_arb.original_query == q_arb
    assert prof_arb.legal_category == "jurisdiction_arbitrability"
    assert prof_arb.procedural_stage == "pre_reference"
    assert prof_arb.question_nature == "jurisdiction"
    assert "non-arbitrable" in prof_arb.expansion_terms

    # 2. Section 34 award fraud challenge
    q_sec34 = "When can an arbitral award be set aside under Section 34(2)(b)(ii) if induced by fraud?"
    prof_sec34 = analyze_legal_issue(q_sec34)
    assert prof_sec34.legal_category == "award_challenge"
    assert prof_sec34.procedural_stage == "post_award_challenge"

    # 3. Bank-guarantee fraud
    q_bg = "When does egregious fraud justify restraining encashment of an unconditional bank guarantee?"
    prof_bg = analyze_legal_issue(q_bg)
    assert prof_bg.legal_category == "interim_relief"
    assert prof_bg.procedural_stage == "interim_stage"
    assert "unconditional bank guarantee" in prof_bg.legal_concepts

    # 4. General fraud query without arbitration must NOT assume arbitration
    q_gen_fraud = "What standard of pleading is required to prove civil fraud in a commercial sale contract?"
    prof_gen = analyze_legal_issue(q_gen_fraud)
    assert prof_gen.legal_category == "general_civil_commercial"
    assert prof_gen.procedural_stage == "general"
    assert "arbitration" not in prof_gen.expanded_query.lower()


def test_evidence_classifier_safeguards_sec34_counsel_consent_and_direct_reasoning() -> None:
    doc_id = uuid.uuid4()
    arbitrability_issue = analyze_legal_issue(
        "What principles have Indian courts established for determining whether a contractual dispute "
        "can be referred to arbitration when one party alleges fraud?"
    )

    # 1. Bare Section 34(2)(b)(ii) statutory quote -> STATUTORY_CONTEXT, NOT DIRECTLY_RELEVANT
    sec34_quote = (
        "Explanation 1.—For the avoidance of any doubt, it is clarified that an award is in conflict "
        "with the public policy of India, only if,— (i) the making of the award was induced or affected "
        "by fraud or corruption or was in violation of section 75 or section 81."
    )
    cls_quote = classify_passage_evidence(
        passage_id=1229,
        document_id=doc_id,
        physical_page_numbers=[38],
        passage_text=sec34_quote,
        issue_profile=arbitrability_issue,
    )
    assert cls_quote.classification == EvidenceRelevanceLabel.STATUTORY_CONTEXT
    assert cls_quote.statement_type == "statutory_quotation"
    assert cls_quote.passage_text == sec34_quote

    # 2. Judicial analysis of Section 34 fraud without arbitrability -> RELATED_DIFFERENT_ISSUE
    sec34_holding = (
        "Held: Under Section 34(2)(b) Explanation 1, an arbitral award may be set aside where the party "
        "crosses a high threshold and shows the making of the award was induced by egregious fraud or corruption."
    )
    cls_sec34_hold = classify_passage_evidence(
        passage_id=1266,
        document_id=doc_id,
        physical_page_numbers=[82],
        passage_text=sec34_holding,
        issue_profile=arbitrability_issue,
    )
    assert cls_sec34_hold.classification == EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE

    # 3. Same Section 34 holding IS DIRECTLY_RELEVANT when user asks about Section 34 award challenge!
    sec34_issue = analyze_legal_issue(
        "When can an arbitral award be set aside under Section 34(2)(b) if the making of the award was induced by fraud?"
    )
    cls_sec34_matched = classify_passage_evidence(
        passage_id=1266,
        document_id=doc_id,
        physical_page_numbers=[82],
        passage_text=sec34_holding,
        issue_profile=sec34_issue,
    )
    assert cls_sec34_matched.classification == EvidenceRelevanceLabel.DIRECTLY_RELEVANT

    # 4. Surrounding judicial reasoning explicitly on arbitrability of fraud -> DIRECTLY_RELEVANT
    arb_doctrine = (
        "Held: Serious allegations of fraud permeating the entire contract and arbitration agreement "
        "may render the dispute non-arbitrable, whereas simple allegations of fraud can be referred to arbitration."
    )
    cls_doctrine = classify_passage_evidence(
        passage_id=9999,
        document_id=doc_id,
        physical_page_numbers=[10],
        passage_text=arb_doctrine,
        issue_profile=arbitrability_issue,
    )
    assert cls_doctrine.classification == EvidenceRelevanceLabel.DIRECTLY_RELEVANT
    assert cls_doctrine.statement_type == "judicial_holding"

    # 5. Counsel email claiming fraud is non-arbitrable -> counsel_submission, NOT DIRECTLY_RELEVANT
    counsel_text = (
        "Even before the hearing, counsel for HHEC sent an e-mail requesting deferment of the hearing "
        "as the appeal challenged appointment because matters involving fraud are not arbitrable."
    )
    cls_counsel = classify_passage_evidence(
        passage_id=730,
        document_id=doc_id,
        physical_page_numbers=[5],
        passage_text=counsel_text,
        issue_profile=arbitrability_issue,
    )
    assert cls_counsel.statement_type == "counsel_submission"
    assert cls_counsel.classification != EvidenceRelevanceLabel.DIRECTLY_RELEVANT

    # 6. Consent order barring fraud pleas -> consent_order, RELATED_DIFFERENT_ISSUE
    consent_text = (
        "Learned counsels also state, they agree with the following: 1. The parties shall not be entitled "
        "to raise any allegations of fraud in their claim/counter-claim before the learned Arbitrator."
    )
    cls_consent = classify_passage_evidence(
        passage_id=632,
        document_id=doc_id,
        physical_page_numbers=[8],
        passage_text=consent_text,
        issue_profile=arbitrability_issue,
    )
    assert cls_consent.statement_type == "consent_order"
    assert cls_consent.classification == EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE


def test_diversity_aware_reranking_caps_monopolization_without_losing_stronger_evidence() -> None:
    issue = analyze_legal_issue("When can an arbitral award be set aside for patent illegality under Section 34?")
    doc_a, doc_b, doc_c, doc_d = uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

    def _item(pid: int, doc_id: uuid.UUID, b_rank: int, label: EvidenceRelevanceLabel) -> RetrievalResultItem:
        ev = classify_passage_evidence(
            passage_id=pid,
            document_id=doc_id,
            physical_page_numbers=[1],
            passage_text="Held: Under Section 34(2A), patent illegality invalidates an award.",
            issue_profile=issue,
        )
        # Override label explicitly to test selection math cleanly
        ev_custom = SimpleNamespace(
            passage_id=pid,
            document_id=doc_id,
            physical_page_numbers=[1],
            passage_text=ev.passage_text,
            classification=label,
            statement_type="judicial_holding",
            justification="test",
            relevant_issue_identified="Section 34",
            to_dict=ev.to_dict,
        )
        return RetrievalResultItem(
            passage_id=pid,
            passage_text=ev.passage_text,
            document_id=doc_id,
            original_filename=f"{doc_id}.pdf",
            local_filename=f"{doc_id}.pdf",
            court="Supreme Court of India",
            year=2019,
            bench=None,
            document_type="final_judgment",
            commercial_status="unverified",
            physical_page_numbers=[1],
            bm25_rank=b_rank,
            bm25_score=10.0 - b_rank * 0.1,
            semantic_rank=b_rank,
            semantic_similarity=0.8,
            rrf_score=0.03,
            baseline_rank=b_rank,
            evidence_classification=ev_custom,  # type: ignore[arg-type]
        )

    # Doc A dominates baseline ranks 1-4; Doc B/C/D have direct evidence at ranks 5-7
    pool = [
        _item(1, doc_a, 1, EvidenceRelevanceLabel.DIRECTLY_RELEVANT),
        _item(2, doc_a, 2, EvidenceRelevanceLabel.DIRECTLY_RELEVANT),
        _item(3, doc_a, 3, EvidenceRelevanceLabel.DIRECTLY_RELEVANT),
        _item(4, doc_a, 4, EvidenceRelevanceLabel.DIRECTLY_RELEVANT),
        _item(5, doc_b, 5, EvidenceRelevanceLabel.DIRECTLY_RELEVANT),
        _item(6, doc_c, 6, EvidenceRelevanceLabel.DIRECTLY_RELEVANT),
        _item(7, doc_d, 7, EvidenceRelevanceLabel.STATUTORY_CONTEXT),
    ]
    selected, stat_ctx = select_diverse_evidence(pool, top_k=5, max_per_doc=2)
    selected_ids = [item.passage_id for item in selected]
    # Picks top 2 from Doc A (1, 2), then Doc B (5) & Doc C (6) ahead of 3rd/4th Doc A (3),
    # and prefers Doc A's deferred DIRECTLY_RELEVANT (3) over Doc D's STATUTORY_CONTEXT (7)!
    assert selected_ids == [1, 2, 5, 6, 3]
    assert len(stat_ctx) == 1 and stat_ctx[0].passage_id == 7
    assert selected[0].baseline_rank == 1 and selected[0].bm25_score is not None


def test_qa_service_with_issue_awareness_abstains_and_discloses_lack_of_direct_fraud_arbitrability() -> None:
    doc_id = uuid.uuid4()
    doc = Document(
        id=doc_id,
        original_filename="2019_7_522_606_EN.pdf",
        local_filename="SC_2019_2019_7_522_606_EN.pdf",
        relative_path="precedent_expansion/judgments/supreme_court/2019_7_522_606_EN.pdf",
        sha256_hash="c" * 64,
        file_size_bytes=50000,
        court_name="Supreme Court of India",
        year=2019,
        document_type=DocumentType.FINAL_JUDGMENT,
        commercial_status=CommercialStatus.UNVERIFIED,
    )
    page = DocumentPage(
        id=uuid.uuid4(),
        document_id=doc_id,
        page_number=38,
        raw_text="Explanation 1.—An award is in conflict with the public policy of India if induced or affected by fraud or corruption.",
        clean_text="Explanation 1.—An award is in conflict with the public policy of India if induced or affected by fraud or corruption.",
        page_char_count=118,
        extraction_status=PageExtractionStatus.SUCCESS,
    )
    passage = Passage(
        id=1229,
        document_id=doc_id,
        content=page.clean_text,
        content_hash="d" * 64,
        chunk_index=31,
        start_char=0,
        end_char=len(page.clean_text),
    )
    passage.document = doc
    span = PassagePageSpan(
        passage_id=1229,
        document_page_id=page.id,
        passage_start_char=0,
        passage_end_char=len(page.clean_text),
        page_start_char=0,
        page_end_char=len(page.clean_text),
    )
    span.document_page = page
    passage.page_spans = [span]

    question = (
        "What principles have Indian courts established for determining whether a contractual dispute "
        "can be referred to arbitration when one party alleges fraud?"
    )
    issue = analyze_legal_issue(question)
    cls_1229 = classify_passage_evidence(
        passage_id=1229,
        document_id=doc_id,
        physical_page_numbers=[38],
        passage_text=passage.content,
        issue_profile=issue,
    )

    class _MockRetriever:
        def search(self, **kwargs):
            return RetrievalResponseData(
                query=question,
                mode="hybrid",
                top_k=3,
                timing_ms=25.0,
                index_metadata={"issue_aware": True},
                issue_profile=issue,
                results=[
                    RetrievalResultItem(
                        passage_id=1229,
                        passage_text=passage.content,
                        document_id=doc_id,
                        original_filename=doc.original_filename,
                        local_filename=doc.local_filename,
                        court=doc.court_name,
                        year=doc.year,
                        bench=None,
                        document_type=doc.document_type.value,
                        commercial_status=doc.commercial_status.value,
                        physical_page_numbers=[38],
                        rrf_score=0.032,
                        baseline_rank=1,
                        evidence_classification=cls_1229,
                    )
                ],
            )

    captured_messages: list[list[dict[str, str]]] = []

    class _MockGroq:
        model_name = "openai/gpt-oss-120b"
        max_tokens = 1536

        def generate_answer(self, messages):
            captured_messages.append(messages)
            return LLMRawAnswer(
                answer="Section 34 addresses awards induced by fraud, not pre-reference arbitrability.",
                key_points=["Section 34(2)(b) covers award challenges for fraud."],
                reasoning_summary="Statutory context only.",
                citations=[
                    LLMCitationCandidate(
                        citation_id="E1",
                        page_numbers=[38],
                        supporting_excerpt="induced or affected by fraud or corruption.",
                    )
                ],
                limitations=[],
                confidence="medium",
                abstained=False,
            )

    class _MockSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def commit(self):
            return None

    qa_service = QAService(
        settings=Settings(groq_api_key="test-key"),  # type: ignore[arg-type]
        session_factory=_MockSession,  # type: ignore[arg-type]
        retriever=_MockRetriever(),  # type: ignore[arg-type]
        groq_client_factory=lambda _s: _MockGroq(),  # type: ignore[arg-type]
    )
    # Monkeypatch DB provenance lookup & persistence cleanly on the instance
    qa_service._persist_turn = lambda **_kw: (uuid.uuid4(), uuid.uuid4())  # type: ignore[method-assign]
    import app.generation.qa_service as qa_mod
    orig_repo = qa_mod.PassageRepository
    qa_mod.PassageRepository = lambda _s: SimpleNamespace(  # type: ignore[assignment]
        get_by_ids_with_provenance=lambda _ids: {1229: passage}
    )
    try:
        res = qa_service.answer_question(question=question, retrieval_mode="hybrid", top_k=3)
    finally:
        qa_mod.PassageRepository = orig_repo

    assert res.abstained is True
    assert res.confidence == "low"
    assert res.evidence_summary == {"STATUTORY_CONTEXT": 1}
    assert any("No directly relevant judicial holding" in lim for lim in res.limitations)
    # Exact substring citation to Section 34 statutory context still verified!
    assert len(res.citations) == 1
    assert res.citations[0].passage_id == 1229
    # Prompt included ISSUE FOCUS and role="STATUTORY_CONTEXT" within budget
    assert captured_messages
    assert 'role="STATUTORY_CONTEXT"' in captured_messages[0][1]["content"]
    assert estimate_messages_tokens(captured_messages[0]) + 1536 <= 7400
    assert detect_statement_type(passage.content) == "statutory_quotation"


def _make_classified_item(
    *,
    pid: int,
    doc_id: uuid.UUID,
    b_rank: int,
    rrf_score: float,
    label: EvidenceRelevanceLabel,
    text: str,
    pages: list[int],
    stmt_type: str = "judicial_holding",
    issue_name: str = "Section 34 review",
) -> RetrievalResultItem:
    ev_custom = SimpleNamespace(
        passage_id=pid,
        document_id=doc_id,
        physical_page_numbers=pages,
        passage_text=text,
        classification=label,
        statement_type=stmt_type,
        justification="test",
        relevant_issue_identified=issue_name,
        to_dict=lambda: {"passage_id": pid, "classification": label.value},
    )
    return RetrievalResultItem(
        passage_id=pid,
        passage_text=text,
        document_id=doc_id,
        original_filename=f"{doc_id}.pdf",
        local_filename=f"{doc_id}.pdf",
        court="Supreme Court of India",
        year=2020,
        bench=None,
        document_type="final_judgment",
        commercial_status="unverified",
        physical_page_numbers=pages,
        bm25_rank=b_rank,
        bm25_score=None,
        semantic_rank=b_rank,
        semantic_similarity=None,
        rrf_score=rrf_score,
        baseline_rank=b_rank,
        evidence_classification=ev_custom,  # type: ignore[arg-type]
    )


def test_adaptive_diversity_retains_more_than_two_distinct_passages_when_alternatives_are_weak() -> None:
    doc_main, doc_weak1, doc_weak2 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    pool = [
        _make_classified_item(
            pid=101,
            doc_id=doc_main,
            b_rank=1,
            rrf_score=0.032,
            label=EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            pages=[4, 5],
            issue_name="Jurisdiction threshold",
            text="Held: Under Section 12(1)(c) of the Commercial Courts Act, specified value depends on market value on suit filing date.",
        ),
        _make_classified_item(
            pid=102,
            doc_id=doc_main,
            b_rank=2,
            rrf_score=0.031,
            label=EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            pages=[11, 12],
            issue_name="Objection timing & waiver",
            text="We further hold that pecuniary jurisdiction objections must be raised at the earliest possible opportunity before framing issues.",
        ),
        _make_classified_item(
            pid=103,
            doc_id=doc_main,
            b_rank=3,
            rrf_score=0.030,
            label=EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            pages=[18, 19],
            issue_name="Plaint amendment valuation",
            text="Therefore, subsequent reduction of claim by amendment cannot divest the Commercial Court of jurisdiction validly vested initially.",
        ),
        _make_classified_item(
            pid=104,
            doc_id=doc_main,
            b_rank=4,
            rrf_score=0.029,
            label=EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            pages=[24],
            issue_name="Appellate remand relief",
            text="For the reasons aforesaid, the transfer order passed by the learned Judge is set aside and the suit stands restored.",
        ),
        _make_classified_item(
            pid=201,
            doc_id=doc_weak1,
            b_rank=18,
            rrf_score=0.013,
            label=EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            pages=[9],
            issue_name="Procedural costs",
            text="Observed in passing that commercial suits follow strict timelines and filing fee rules.",
            stmt_type="judicial_observation",
        ),
        _make_classified_item(
            pid=301,
            doc_id=doc_weak2,
            b_rank=24,
            rrf_score=0.011,
            label=EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            pages=[3],
            issue_name="General civil jurisdiction",
            text="Observed that ordinary civil courts retain residual cognizance where statute does not expressly exclude them.",
            stmt_type="judicial_observation",
        ),
    ]

    # Fixed cap evicts doc_main's 3rd and 4th holdings (103, 104) in favor of weak ranks 18 & 24!
    fixed_selected, _ = select_diverse_evidence(pool, top_k=4, max_per_doc=2, diversity_mode="fixed_cap")
    assert [x.passage_id for x in fixed_selected] == [101, 102, 201, 301]

    # Adaptive retains all 4 distinct, high-RRF holdings from doc_main ahead of weak tail ranks 18 & 24
    trace: list[dict[str, object]] = []
    policy: dict[str, object] = {}
    adaptive_selected, _ = select_diverse_evidence(
        pool,
        top_k=4,
        max_per_doc=2,
        diversity_mode="adaptive",
        selection_trace_out=trace,
        policy_summary_out=policy,
    )
    assert [x.passage_id for x in adaptive_selected] == [101, 102, 103, 104]
    assert policy["max_passages_from_single_doc"] == 4
    assert "DIRECTLY_RELEVANT" in policy["relaxed_tiers"]  # type: ignore[operator]
    assert trace[2]["distinct_reasoning"] is True


def test_adaptive_diversity_prefers_comparable_distinct_judgments_and_preserves_tiers() -> None:
    doc_sc, doc_hc, doc_other = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    pool = [
        _make_classified_item(
            pid=11,
            doc_id=doc_sc,
            b_rank=1,
            rrf_score=0.032,
            label=EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            pages=[11],
            text="Held: Unconditional bank guarantees must be honoured except in egregious fraud vitiating foundation.",
        ),
        _make_classified_item(
            pid=12,
            doc_id=doc_sc,
            b_rank=2,
            rrf_score=0.031,
            label=EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            pages=[13],
            text="Second exception is irretrievable injustice where recovery after arbitration would become impossible.",
        ),
        _make_classified_item(
            pid=13,
            doc_id=doc_sc,
            b_rank=3,
            rrf_score=0.030,
            label=EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            pages=[15],
            text="Further held that strong prima facie proof of special equities must be specifically pleaded before restraint.",
        ),
        _make_classified_item(
            pid=21,
            doc_id=doc_hc,
            b_rank=4,
            rrf_score=0.0295,
            label=EvidenceRelevanceLabel.DIRECTLY_RELEVANT,
            pages=[13],
            stmt_type="judicial_observation",
            text="Delhi High Court observed that contractual disputes over termination do not constitute irretrievable injury.",
        ),
        _make_classified_item(
            pid=31,
            doc_id=doc_other,
            b_rank=2,
            rrf_score=0.0315,
            label=EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE,
            pages=[22],
            text="Section 34(2)(b) public policy applies to arbitral award challenge rather than bank guarantee injunctions.",
        ),
    ]

    selected, _ = select_diverse_evidence(pool, top_k=4, max_per_doc=2, diversity_mode="adaptive")
    selected_ids = [x.passage_id for x in selected]
    # Both Supreme Court (doc_sc) and comparable High Court (doc_hc) are selected inside top 4,
    # while RELATED_DIFFERENT_ISSUE (31) NEVER displaces doc_sc's 3rd passage (13)!
    assert 31 not in selected_ids
    assert set(selected_ids) == {11, 12, 13, 21}
    assert selected_ids.index(21) < selected_ids.index(13)


def test_evidence_function_separation_and_judgment_context_calibration() -> None:
    # 1. Jurisdiction precedence vs bare "waiver" (E06 pattern)
    q_jur = (
        "Can consent, waiver, estoppel, or res judicata confer subject-matter jurisdiction "
        "on a statutory tribunal or Civil Court over disputes excluded by statute?"
    )
    prof_jur = analyze_legal_issue(q_jur)
    assert prof_jur.legal_category == "jurisdiction_arbitrability"

    doc_main = uuid.uuid4()
    cls_juris_rule = classify_passage_evidence(
        passage_id=241,
        document_id=doc_main,
        physical_page_numbers=[5],
        passage_text=(
            "Neither estoppel nor res judicata can give the court jurisdiction under the Acts "
            "which those Acts say it is not to have. The Rent Control Acts operate in rem."
        ),
        issue_profile=prof_jur,
    )
    assert cls_juris_rule.classification == EvidenceRelevanceLabel.DIRECTLY_RELEVANT
    assert cls_juris_rule.evidence_function == EvidenceFunction.LEGAL_PRINCIPLE

    # 2. Specific Relief Act query must NOT promote Limitation Act 1963 via shared "1963"/"Section" (E09 pattern)
    q_sra = (
        "Under the Specific Relief Act, 1963 as amended in 2018 (Sections 10, 14(d), 20A, and 41(ha)), "
        "when is a commercial highway concession contract determinable and barred from specific performance or injunction?"
    )
    prof_sra = analyze_legal_issue(q_sra)
    doc_lim = uuid.uuid4()
    cls_lim_offtopic = classify_passage_evidence(
        passage_id=791,
        document_id=doc_lim,
        physical_page_numbers=[2],
        passage_text=(
            "Held: Under Section 34(3) Arbitration Act and Section 29(2) Limitation Act, 1963, "
            "the period for challenging an arbitral award cannot be extended under Section 5."
        ),
        issue_profile=prof_sra,
    )
    assert cls_lim_offtopic.classification == EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE

    # 3. Same-judgment factual/procedural/statutory context keeps its relevance label while linking to direct authority
    cls_sra_holding = classify_passage_evidence(
        passage_id=725,
        document_id=doc_main,
        physical_page_numbers=[22],
        passage_text=(
            "Mr. Gupta's attempt to meet the requirements of Section 20A and 41(ha) of the Specific Relief Act "
            "does not persuade me to grant an injunction impeding completion of the highway infrastructure project."
        ),
        issue_profile=prof_sra,
    )
    assert cls_sra_holding.classification == EvidenceRelevanceLabel.DIRECTLY_RELEVANT
    assert cls_sra_holding.evidence_function == EvidenceFunction.JUDICIAL_REASONING

    cls_sra_facts = classify_passage_evidence(
        passage_id=712,
        document_id=doc_main,
        physical_page_numbers=[8],
        passage_text=(
            "Repair and maintenance work on the Highway Project from Km 0+000 to Km 66+000 faced delays "
            "despite repeated concession agreement cure notices prior to termination."
        ),
        issue_profile=prof_sra,
    )
    cls_sra_counsel = classify_passage_evidence(
        passage_id=799,
        document_id=doc_main,
        physical_page_numbers=[10],
        passage_text=(
            "Learned senior counsel submits that termination of the concession contract was arbitrary "
            "and specific performance should be granted despite statutory bars."
        ),
        issue_profile=prof_sra,
    )
    assert cls_sra_counsel.evidence_function == EvidenceFunction.PARTY_SUBMISSION

    calibrated = calibrate_judgment_evidence_context(
        [cls_sra_holding, cls_sra_facts, cls_sra_counsel, cls_lim_offtopic],
        issue_profile=prof_sra,
    )
    by_pid = {c.passage_id: c for c in calibrated}
    # Factual context keeps INDIRECTLY_RELEVANT (NOT upgraded to DIRECTLY_RELEVANT!), but gains judgment context link
    assert by_pid[712].classification == EvidenceRelevanceLabel.INDIRECTLY_RELEVANT
    assert by_pid[712].evidence_function == EvidenceFunction.FACTUAL_BACKGROUND
    assert by_pid[712].provides_judgment_context is True
    assert by_pid[712].context_for_passage_ids == [725]
    # Counsel submission is NEVER promoted into judgment context support
    assert by_pid[799].provides_judgment_context is False
    assert by_pid[799].classification != EvidenceRelevanceLabel.DIRECTLY_RELEVANT
    # Unrelated Limitation Act judgment remains unaffected
    assert by_pid[791].classification == EvidenceRelevanceLabel.RELATED_DIFFERENT_ISSUE
    assert by_pid[791].provides_judgment_context is False
