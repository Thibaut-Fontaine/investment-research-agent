from uuid import UUID, uuid4

import pytest

from app.agents.context import ResearchContext
from app.agents.llm import NullLLM
from app.agents.nodes import (
    _detect_numeric_contradictions,
    _select_primary,
    report_node,
    research_node,
)
from app.agents.planner import CorpusContext, ResearchPlan
from app.core.config import get_settings
from app.db.models import DocumentType, UserRole
from app.schemas.research import (
    EvidenceItem,
    FactCandidate,
    SearchDocumentsInput,
    SearchDocumentsOutput,
    SearchFilters,
)
from app.services.research_service import ask_question
from app.tools.service import ToolRunner

pytestmark = pytest.mark.integration


def test_financial_workflow_end_to_end(db_session, users, ingested_corpus):
    query = ask_question(
        db_session,
        users[UserRole.EQUITY_ANALYST],
        "Compare Schneider Electric revenue across FY2022, FY2023 and FY2024.",
    )
    answer = query.answer
    assert answer is not None
    assert answer["refusal"] is False
    assert answer["routing"]["intent"] == "financial_comparison"
    assert "financial" in answer["routing"]["agents_run"]
    tools = [t["tool"] for t in answer["routing"]["tool_calls"]]
    assert "compare_financial_periods" in tools
    assert "calculate_variance" in tools
    assert "verify_claim" in tools
    assert len(answer["comparisons"]) == 1
    revenue = answer["comparisons"][0]
    assert [p["period"] for p in revenue["periods"]] == [2022, 2023, 2024]
    assert [p["value"] for p in revenue["periods"]] == [41635, 45000, 48200]
    assert revenue["changes"][0]["percentage_change"] == pytest.approx(8.08, abs=0.01)
    assert answer["citations"]
    assert all(c["page_number"] == 1 for c in answer["citations"])


def test_workflow_routes_directly_to_report_when_no_evidence(db_session, users, ingested_corpus):
    query = ask_question(
        db_session,
        users[UserRole.EQUITY_ANALYST],
        "What was Apple's revenue in 2024?",
    )
    answer = query.answer
    assert answer["refusal"] is True
    assert answer["routing"]["intent"] == "out_of_scope"
    assert "financial" not in answer["routing"]["agents_run"]
    assert answer["missing_evidence"]


def test_missing_metric_refuses_without_speculation(db_session, users, ingested_corpus):
    query = ask_question(
        db_session,
        users[UserRole.EQUITY_ANALYST],
        "What was Schneider Electric's Scope 3 emissions in FY2024?",
    )
    answer = query.answer
    assert answer["refusal"] is True
    assert answer["missing_evidence"]
    assert not answer["comparisons"]


def test_numeric_contradiction_detection():
    a = FactCandidate(
        period=2022,
        value=41635,
        unit="million",
        currency="EUR",
        document_id="00000000-0000-0000-0000-000000000001",  # type: ignore[arg-type]
        document_title="Annual Report 2022",
        document_fiscal_year=2022,
        row_label="Revenue",
        page_number=10,
        quote="Revenue 41,635",
        verified=True,
    )
    b = FactCandidate(
        period=2022,
        value=40100,
        unit="million",
        currency="EUR",
        document_id="00000000-0000-0000-0000-000000000002",  # type: ignore[arg-type]
        document_title="ESG Report 2022",
        document_fiscal_year=2022,
        row_label="Total revenue",
        page_number=22,
        quote="Revenue 40,100",
        verified=True,
    )
    contradictions = _detect_numeric_contradictions({"revenue": [a, b]})
    assert len(contradictions) == 1
    assert contradictions[0].period == 2022
    assert contradictions[0].source_a.document_title != contradictions[0].source_b.document_title


def test_contradiction_label_normalization_matches_units():
    from app.agents.nodes import _normalize_label

    assert _normalize_label("Total Scope 1 & 2 (market-based) (tCO2e)") == _normalize_label(
        "Scope 1 and 2 (market based)"
    )
    assert _normalize_label("Net sales (EUR million)") == _normalize_label("Net sales")
    assert _normalize_label("Total net sales 43,070 42,997 +0.2 % +5.3 %") == _normalize_label(
        "Net sales"
    )
    assert _normalize_label("Scope 1 & 2 (tCO2e)") != _normalize_label("Scope 3 (tCO2e)")


def test_selector_prefers_exact_metric_phrasing():
    from app.agents.nodes import _select_primary

    base = dict(
        period=2024,
        currency="EUR",
        document_id="00000000-0000-0000-0000-000000000001",  # type: ignore[arg-type]
        document_title="Sanofi 20-F 2024",
        document_fiscal_year=2024,
        page_number=67,
        quote="Net income 5,744; net income attributable to equity holders 5,560",
        verified=True,
        unit="million",
    )
    generic = FactCandidate(value=5744, row_label="Net income", **base)
    exact = FactCandidate(
        value=5560, row_label="Net income attributable to equity holders", **base
    )
    chosen = _select_primary([generic, exact], 2024, "net income attributable to equity holders")
    assert chosen is not None
    assert chosen.value == 5560


def test_same_values_do_not_trigger_contradiction():
    base = dict(
        period=2022,
        value=41635,
        unit="million",
        currency="EUR",
        document_fiscal_year=2022,
        row_label="Revenue",
        page_number=10,
        quote="Revenue 41,635",
        verified=True,
    )
    a = FactCandidate(document_id="00000000-0000-0000-0000-000000000001", document_title="A", **base)  # type: ignore[arg-type]
    b = FactCandidate(document_id="00000000-0000-0000-0000-000000000002", document_title="B", **base)  # type: ignore[arg-type]
    assert _detect_numeric_contradictions({"revenue": [a, b]}) == []


def _candidate(**overrides):
    base = dict(
        period=2022,
        value=41635,
        unit="million",
        currency="EUR",
        document_id=UUID("00000000-0000-0000-0000-000000000001"),
        document_title="Annual Report 2022",
        document_doc_type=DocumentType.ANNUAL_REPORT,
        document_fiscal_year=2022,
        row_label="Revenue",
        page_number=10,
        quote="Revenue 41,635",
        source_kind="table",
        verified=True,
    )
    base.update(overrides)
    return FactCandidate(**base)  # type: ignore[arg-type]


def test_selector_prefers_consolidated_over_segment_caption():
    consolidated = _candidate(
        value=48200,
        period=2024,
        document_fiscal_year=2024,
        row_label="Revenue",
        table_caption="Consolidated income statement",
    )
    segment = _candidate(
        value=500000,
        period=2024,
        document_fiscal_year=2024,
        document_id=UUID("00000000-0000-0000-0000-000000000002"),
        document_title="Segment reporting",
        row_label="Revenue",
        table_caption="Revenue by segment",
    )
    chosen = _select_primary([segment, consolidated], 2024, "revenue", "revenue")
    assert chosen is not None
    assert chosen.value == 48200


def test_unitless_value_is_comparable_to_billion_scale():
    raw = _candidate(value=41635, unit=None)
    billions = _candidate(
        value=41.6,
        unit="billion",
        document_id=UUID("00000000-0000-0000-0000-000000000002"),
        document_title="ESG Report 2022",
    )
    assert _detect_numeric_contradictions({"revenue": [raw, billions]}) == []


def test_same_scale_values_do_contradict():
    a = _candidate(value=43070)
    b = _candidate(
        value=37817,
        document_id=UUID("00000000-0000-0000-0000-000000000002"),
        document_title="ESG Report 2022",
    )
    contradictions = _detect_numeric_contradictions({"revenue": [a, b]})
    assert len(contradictions) == 1
    assert {contradictions[0].source_a.value, contradictions[0].source_b.value} == {
        43070.0,
        37817.0,
    }


def test_footnote_digits_do_not_split_identical_labels():
    a = _candidate(value=43070, row_label="Revenue (2)")
    b = _candidate(
        value=37817,
        document_id=UUID("00000000-0000-0000-0000-000000000002"),
        document_title="ESG Report 2022",
        row_label="Revenue",
    )
    assert len(_detect_numeric_contradictions({"revenue": [a, b]})) == 1


def test_scope_labels_keep_their_number_and_stay_distinct():
    from app.agents.nodes import _normalize_label

    assert _normalize_label("Scope 1 emissions") != _normalize_label("Scope 2 emissions")
    a = _candidate(value=100, row_label="Scope 1 emissions")
    b = _candidate(
        value=200,
        document_id=UUID("00000000-0000-0000-0000-000000000002"),
        document_title="ESG Report 2022",
        row_label="Scope 2 emissions",
    )
    assert _detect_numeric_contradictions({"scope1_emissions": [a, b]}) == []


def test_contradiction_compares_every_candidate_in_a_document():
    first = _candidate(value=43070, document_title="Annual Report 2022")
    restated = _candidate(
        value=41081,
        page_number=12,
        quote="Revenue 41,081",
    )
    other = _candidate(
        value=43070,
        document_id=UUID("00000000-0000-0000-0000-000000000002"),
        document_title="ESG Report 2022",
    )
    contradictions = _detect_numeric_contradictions(
        {"revenue": [first, restated, other]}
    )
    assert len(contradictions) == 1
    assert {contradictions[0].source_a.value, contradictions[0].source_b.value} == {
        41081.0,
        43070.0,
    }


class _ScopedTool:
    """Returns foreign evidence only when the caller drops the document scope."""

    def __init__(self, foreign: EvidenceItem) -> None:
        self.foreign = foreign
        self.calls: list[SearchDocumentsInput] = []
        self.traces: list = []

    def search_documents(self, payload: SearchDocumentsInput) -> SearchDocumentsOutput:
        self.calls.append(payload)
        results = [] if payload.filters.document_ids else [self.foreign]
        return SearchDocumentsOutput(
            query=payload.query,
            results=results,
            candidate_count=len(results),
            duration_ms=0.0,
        )


def test_broaden_step_keeps_the_requested_document_scope(db_session, users):
    target = uuid4()
    foreign = EvidenceItem(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Unrequested Annual Report",
        company="Schneider Electric",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2022,
        page_number=3,
        excerpt="Renewable electricity sourcing across all sites.",
    )
    tool = _ScopedTool(foreign)
    user = users[UserRole.EQUITY_ANALYST]
    ctx = ResearchContext(
        db=db_session,
        user=user,
        settings=get_settings(),
        llm=NullLLM(),
        corpus=CorpusContext(
            companies={"Schneider Electric": [2022]}, doc_types=["annual_report"]
        ),
        tool=tool,  # type: ignore[arg-type]
        request_filters=SearchFilters(document_ids=[target]),
    )
    research_node(
        {
            "question": (
                "What does Schneider Electric say about renewable electricity sourcing?"
            ),
            "agents_run": [],
            "missing": [],
        },
        ctx,
    )
    assert ctx.evidence == []
    assert tool.calls
    assert all(call.filters.document_ids == [target] for call in tool.calls)


def _report_ctx(db_session, users) -> ResearchContext:
    user = users[UserRole.EQUITY_ANALYST]
    ctx = ResearchContext(
        db=db_session,
        user=user,
        settings=get_settings(),
        llm=NullLLM(),
        corpus=CorpusContext(companies={"Sanofi": [2024]}, doc_types=[]),
        tool=ToolRunner(db_session, user),
    )
    ctx.add_evidence(
        EvidenceItem(
            chunk_id=uuid4(),
            document_id=uuid4(),
            document_title="Sanofi 20-F 2024",
            company="Sanofi",
            doc_type=DocumentType.ANNUAL_REPORT,
            fiscal_year=2024,
            page_number=225,
            excerpt="Opella, the consumer healthcare business, is presented as discontinued operations.",
        )
    )
    return ctx


def _report_state(intent: str, needs_financial: bool) -> dict:
    return {
        "question": "What does Sanofi say about the Opella disposal?",
        "plan": ResearchPlan(
            company="Sanofi",
            intent=intent,
            needs_financial=needs_financial,
        ),
        "facts": [],
        "comparisons": [],
        "contradictions": [],
        "missing": [],
        "refusal": False,
        "agents_run": [],
    }


def test_qualitative_plan_without_facts_is_not_a_financial_refusal(db_session, users):
    """A qualitative question must not be refused just because a stale
    ``needs_financial`` flag is set and no financial fact exists."""
    result = report_node(
        _report_state("qualitative", needs_financial=True), _report_ctx(db_session, users)
    )
    answer = result["answer"]
    assert answer.refusal is False
    assert not any("No verified financial figure" in item for item in answer.missing_evidence)


def test_financial_plan_without_verified_facts_still_refuses(db_session, users):
    """Genuine financial questions keep the refusal when no figure is verified."""
    result = report_node(
        _report_state("financial_comparison", needs_financial=True),
        _report_ctx(db_session, users),
    )
    answer = result["answer"]
    assert answer.refusal is True
    assert any("No verified financial figure" in item for item in answer.missing_evidence)


def test_confidence_is_low_when_no_fact_was_verified(db_session, users):
    user = users[UserRole.EQUITY_ANALYST]
    ctx = ResearchContext(
        db=db_session,
        user=user,
        settings=get_settings(),
        llm=NullLLM(),
        corpus=CorpusContext(companies={"Schneider Electric": [2022]}, doc_types=[]),
        tool=ToolRunner(db_session, user),
    )
    ctx.add_evidence(
        EvidenceItem(
            chunk_id=uuid4(),
            document_id=uuid4(),
            document_title="Annual Report 2022",
            company="Schneider Electric",
            doc_type=DocumentType.ANNUAL_REPORT,
            fiscal_year=2022,
            page_number=1,
            excerpt="The group describes its strategy.",
        )
    )
    result = report_node(
        {
            "question": "What does Schneider Electric say about its strategy?",
            "plan": ResearchPlan(company="Schneider Electric", intent="qualitative"),
            "facts": [],
            "comparisons": [],
            "contradictions": [],
            "missing": [],
            "refusal": False,
            "agents_run": [],
        },
        ctx,
    )
    assert result["answer"].confidence <= 0.3


def test_confidence_stays_high_for_verified_facts(db_session, users, ingested_corpus):
    answer = ask_question(
        db_session,
        users[UserRole.EQUITY_ANALYST],
        "Compare Schneider Electric revenue across FY2022, FY2023 and FY2024.",
    ).answer
    assert answer is not None
    assert answer["confidence"] >= 0.5
