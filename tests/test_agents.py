import pytest

from app.agents.nodes import _detect_numeric_contradictions
from app.db.models import UserRole
from app.schemas.research import FactCandidate
from app.services.research_service import ask_question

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
