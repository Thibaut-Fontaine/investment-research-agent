"""Unit tests for evidence grounding and evaluation integrity.

These tests do not need a database: they exercise the deterministic helpers
that decide whether a number or a narrative claim may be cited.
"""

from uuid import uuid4

from app.agents.nodes import _numbers_are_grounded
from app.schemas.evaluation import EvalQuestion, ExpectedNumber
from app.schemas.research import (
    Citation,
    Contradiction,
    Fact,
    ResearchAnswer,
    RoutingInfo,
    SourceRef,
)
from app.services.evaluation_service import _answer_accuracy, _faithfulness_metrics


def _answer(**overrides) -> ResearchAnswer:  # type: ignore[no-untyped-def]
    defaults = dict(
        question="What was Sanofi's net sales in FY2024?",
        headline="Sanofi: evidence-based findings",
        summary="",
        routing=RoutingInfo(intent="financial_comparison", agents_run=["reporting"]),
    )
    defaults.update(overrides)
    return ResearchAnswer(**defaults)


def _citation(evidence_id: str, excerpt: str) -> Citation:
    return Citation(
        evidence_id=evidence_id,
        document_id=uuid4(),
        document_title="Sanofi Annual Report on Form 20-F 2024",
        company="Sanofi",
        doc_type="annual_report",
        fiscal_year=2024,
        page_number=67,
        excerpt=excerpt,
    )


def _source(value: float, evidence_id: str) -> SourceRef:
    return SourceRef(
        document_id=uuid4(),
        document_title="Sanofi Annual Report on Form 20-F 2024",
        page_number=67,
        value=value,
        unit="million",
        currency="EUR",
        evidence_id=evidence_id,
    )


# --- M3: a fact may only ground the evidence it cites -----------------------


def test_fact_grounds_a_number_only_when_it_cites_that_evidence():
    unrelated = Fact(
        statement="Net sales in FY2024 was 41,081 million.",
        metric="revenue",
        period=2024,
        value=41081,
        evidence_ids=["E9"],
        status="verified",
    )
    assert (
        _numbers_are_grounded(
            "Net sales reached 41,081 million in FY2024 [E1].", {"E1"}, [unrelated], []
        )
        is False
    )

    related = unrelated.model_copy(update={"evidence_ids": ["E1"]})
    assert (
        _numbers_are_grounded(
            "Net sales reached 41,081 million in FY2024 [E1].", {"E1"}, [related], []
        )
        is True
    )


def test_deterministic_summary_cites_its_own_facts_and_passes():
    fact = Fact(
        statement="Net sales in FY2024 was EUR 41,081 million.",
        metric="revenue",
        period=2024,
        value=41081,
        evidence_ids=["E3"],
        status="verified",
    )
    summary = f"{fact.statement} [E3]"
    assert _numbers_are_grounded(summary, {"E3"}, [fact], []) is True


# --- M5: narrative claims and evaluation numbers ---------------------------


def test_narrative_claim_with_unbacked_citation_fails_citation_correctness():
    answer = _answer(
        verified_facts=[
            Fact(
                statement="The company plans to acquire a competitor in Asia.",
                evidence_ids=["E9"],
                status="verified",
            )
        ],
        citations=[_citation("E1", "Revenue was 41,635 million euros in 2022.")],
    )
    faithfulness, citation_correctness, _ = _faithfulness_metrics(answer)
    assert citation_correctness == 0.0
    assert faithfulness == 0.0


def test_narrative_claim_must_overlap_its_cited_excerpt():
    answer = _answer(
        verified_facts=[
            Fact(
                statement="The company plans to acquire a competitor in Asia.",
                evidence_ids=["E1"],
                status="verified",
            )
        ],
        citations=[_citation("E1", "Revenue was 41,635 million euros in 2022.")],
    )
    faithfulness, citation_correctness, _ = _faithfulness_metrics(answer)
    assert citation_correctness == 0.0
    assert faithfulness == 0.0


def test_supported_narrative_claim_still_passes():
    answer = _answer(
        verified_facts=[
            Fact(
                statement="The company increased renewable electricity sourcing across sites.",
                evidence_ids=["E1"],
                status="verified",
            )
        ],
        citations=[
            _citation(
                "E1",
                "The company increased renewable electricity sourcing across all sites.",
            )
        ],
    )
    faithfulness, citation_correctness, _ = _faithfulness_metrics(answer)
    assert faithfulness == 1.0
    assert citation_correctness == 1.0


def test_contradiction_values_do_not_satisfy_a_non_contradiction_question():
    contradiction = Contradiction(
        metric="revenue",
        period=2023,
        description="Sources disagree on FY2023 net sales.",
        source_a=_source(43070, "E1"),
        source_b=_source(37817, "E2"),
    )
    answer = _answer(
        summary="The two reports disagree.",
        contradictions=[contradiction],
    )
    question = EvalQuestion(
        id="fin-net-sales",
        question="What were Sanofi's net sales in FY2023?",
        category="financial_comparison",
        company="Sanofi",
        expected_numbers=[ExpectedNumber(value=43070)],
    )
    assert _answer_accuracy(question, answer) == 0.0

    contradiction_question = question.model_copy(update={"expect_contradiction": True})
    assert _answer_accuracy(contradiction_question, answer) == 1.0
