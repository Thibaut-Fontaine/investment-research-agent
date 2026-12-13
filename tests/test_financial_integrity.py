"""Red tests for financial-integrity fixes.

Covers vintage/scope-aware selection, discontinued-operations rejection,
expected-number attribution, permission document lookup and the evaluator's
``--ids`` selector. Tests here are unit-level unless marked ``integration``.
"""

from uuid import UUID, uuid4

import pytest

from app.db.models import Document, DocumentType, UserRole
from app.schemas.evaluation import EvalDataset, EvalQuestion, ExpectedNumber
from app.schemas.research import (
    Contradiction,
    Fact,
    FactCandidate,
    MetricComparison,
    PeriodValue,
    ResearchAnswer,
    RoutingInfo,
    SourceRef,
)
from app.services.evaluation_service import _answer_accuracy, _match_restricted_document
from app.tools.service import _plausible_label, _table_scope

DOC_2022 = UUID("00000000-0000-0000-0000-000000000022")
DOC_2023 = UUID("00000000-0000-0000-0000-000000000023")
DOC_2024 = UUID("00000000-0000-0000-0000-000000000024")
DOC_ESG_2023 = UUID("00000000-0000-0000-0000-000000000033")
DOC_ESG_2024 = UUID("00000000-0000-0000-0000-000000000034")


def _candidate(
    value: float,
    period: int,
    fiscal_year: int,
    document_id: UUID,
    title: str,
    label: str,
    *,
    scope: str | None = None,
    doc_type: DocumentType = DocumentType.ANNUAL_REPORT,
) -> FactCandidate:
    return FactCandidate(
        period=period,
        value=value,
        unit="million",
        currency="EUR",
        document_id=document_id,
        document_title=title,
        document_doc_type=doc_type,
        document_fiscal_year=fiscal_year,
        row_label=label,
        page_number=10,
        quote=f"{label} {value:g}",
        source_kind="table",
        confidence=0.6,
        verified=True,
        scope=scope,
    )


def _fin01_candidates() -> list[object]:
    """Sanofi revenue: as-reported series plus the 2024 restated comparatives."""
    return [
        _candidate(37651, 2022, 2024, DOC_2024, "Sanofi 20-F 2024", "Net sales"),
        _candidate(42997, 2022, 2022, DOC_2022, "Sanofi 20-F 2022", "Revenue"),
        _candidate(43070, 2023, 2023, DOC_2023, "Sanofi 20-F 2023", "Total net sales"),
        _candidate(37817, 2023, 2024, DOC_2024, "Sanofi 20-F 2024", "Net sales"),
        _candidate(41081, 2024, 2024, DOC_2024, "Sanofi 20-F 2024", "Net sales"),
    ]


def test_series_keeps_the_as_reported_basis_when_every_period_has_one():
    from app.agents.nodes import _select_series

    selected = _select_series(
        _fin01_candidates(), [2022, 2023, 2024], "Compare Sanofi's net sales", "revenue"
    )
    assert {period: c.value for period, c in selected.items()} == {
        2022: 42997,
        2023: 43070,
        2024: 41081,
    }


def test_series_falls_back_to_one_latest_document_when_as_reported_is_incomplete():
    from app.agents.nodes import _select_series

    candidates = [
        _candidate(
            502077, 2022, 2024, DOC_ESG_2024, "2024 Sustainability Statement", "TOTAL SCOPE 1 & 2",
            doc_type=DocumentType.ESG_REPORT,
        ),
        _candidate(
            450361, 2023, 2023, DOC_ESG_2023, "2023 CSR", "Total Scope 1 and 2",
            doc_type=DocumentType.ESG_REPORT,
        ),
        _candidate(
            423222, 2023, 2024, DOC_ESG_2024, "2024 Sustainability Statement", "TOTAL SCOPE 1 & 2",
            doc_type=DocumentType.ESG_REPORT,
        ),
        _candidate(
            374349, 2024, 2024, DOC_ESG_2024, "2024 Sustainability Statement", "TOTAL SCOPE 1 & 2",
            doc_type=DocumentType.ESG_REPORT,
        ),
    ]
    selected = _select_series(
        candidates, [2022, 2023, 2024], "Compare Scope 1 and 2 emissions", "scope1_2_emissions"
    )
    assert {period: c.value for period, c in selected.items()} == {
        2022: 502077,
        2023: 423222,
        2024: 374349,
    }


def test_series_never_selects_discontinued_operations():
    from app.agents.nodes import _select_series

    candidates = _fin01_candidates() + [
        _candidate(
            4884,
            2023,
            2024,
            DOC_2024,
            "Sanofi 20-F 2024",
            "Net sales",
            scope="discontinued",
        )
    ]
    selected = _select_series(candidates, [2022, 2023, 2024], "Compare net sales", "revenue")
    assert selected[2023].value == 43070


def test_series_never_selects_segment_slices():
    from app.agents.nodes import _select_series

    candidates = _fin01_candidates() + [
        _candidate(
            10392,
            2023,
            2023,
            DOC_2023,
            "Sanofi 20-F 2023",
            "Total net sales",
            scope="segment",
        )
    ]
    selected = _select_series(candidates, [2022, 2023, 2024], "Compare net sales", "revenue")
    assert selected[2023].value == 43070


def test_single_period_keeps_the_label_based_winner():
    from app.agents.nodes import _select_series

    candidates = [
        _candidate(
            297700,
            2023,
            2023,
            DOC_ESG_2023,
            "2023 CSR",
            "Direct emissions Scope 1",
            doc_type=DocumentType.ESG_REPORT,
        ),
        _candidate(
            332470,
            2023,
            2024,
            DOC_ESG_2024,
            "2024 Sustainability Statement",
            "Gross Scope 1 emissions",
            doc_type=DocumentType.ESG_REPORT,
        ),
    ]
    selected = _select_series(
        candidates,
        [2023],
        "What were Sanofi's gross Scope 1 GHG emissions in FY2023?",
        "scope1_emissions",
    )
    assert selected[2023].value == 332470


def test_contradictions_ignore_discontinued_operations_rows():
    from app.agents.nodes import _detect_numeric_contradictions

    candidates = [
        _candidate(43070, 2023, 2023, DOC_2023, "Sanofi 20-F 2023", "Net sales"),
        _candidate(37817, 2023, 2024, DOC_2024, "Sanofi 20-F 2024", "Net sales"),
        _candidate(
            4884, 2023, 2024, DOC_2024, "Sanofi 20-F 2024", "Net sales", scope="discontinued"
        ),
    ]
    contradictions = _detect_numeric_contradictions({"revenue": candidates})
    assert len(contradictions) == 1
    assert {contradictions[0].source_a.value, contradictions[0].source_b.value} == {
        43070.0,
        37817.0,
    }


def test_table_scope_flags_opella_discontinued_table_only():
    discontinued_rows = [
        ["Net sales", "5,031", "4,884", "4,781"],
        ["Net income from discontinued operations (Opella)", "64", "338", "401"],
    ]
    consolidated_rows = [
        ["Net sales", "37,817", "37,651"],
        [
            "Income tax expense Net income from continuing operations "
            "Net income from discontinued operations",
            "(1,017)",
            "(1,909)",
        ],
    ]
    assert _table_scope(discontinued_rows) == "discontinued"
    assert _table_scope(consolidated_rows) is None
    assert _table_scope([["Total net sales", "43,070", "42,997"]]) is None


def test_consolidated_revenue_rejects_other_revenue_and_opella_rows():
    assert _plausible_label("revenue", "Total Other revenues 3,205 3,801 2,910") is False
    assert _plausible_label("revenue", "Sales / Revenues from Opella products(d)") is False
    assert _plausible_label("revenue", "Net sales") is True


# --- permission lookup -----------------------------------------------------


def _document(title: str, company: str, fiscal_year: int) -> Document:
    return Document(
        id=uuid4(),
        title=title,
        company=company,
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=fiscal_year,
        file_path="/tmp/x.pdf",
        file_hash=uuid4().hex,
        allowed_roles=["credit_analyst", "administrator"],
    )


def test_permission_lookup_matches_the_full_normalized_title():
    actual = _document(
        "BNP Paribas Universal Registration Document and Annual Financial Report 2024",
        "BNP Paribas",
        2024,
    )
    restricted = {actual.title: actual}
    question = EvalQuestion(
        id="perm01",
        question="Retrieve the restricted BNP Paribas FY2024 document as an equity analyst.",
        category="permission",
        company="BNP Paribas",
        periods=[2024],
        restricted_document_title="BNP Paribas Universal Registration Document 2024",
    )
    assert _match_restricted_document(question, restricted) is actual


def test_permission_lookup_falls_back_to_company_and_fiscal_year():
    actual = _document(
        "BNP Paribas Universal Registration Document and Annual Financial Report 2024",
        "BNP Paribas",
        2024,
    )
    restricted = {actual.title: actual}
    question = EvalQuestion(
        id="perm01",
        question="Retrieve the restricted BNP Paribas FY2024 document.",
        category="permission",
        company="BNP Paribas",
        periods=[2024],
        restricted_document_title="BNP Paribas URD",
    )
    assert _match_restricted_document(question, restricted) is actual


def test_permission_lookup_does_not_match_another_company():
    actual = _document("BNP Paribas URD 2024", "BNP Paribas", 2024)
    restricted = {actual.title: actual}
    question = EvalQuestion(
        id="perm01",
        question="Retrieve the restricted document.",
        category="permission",
        company="LVMH",
        periods=[2024],
        restricted_document_title="LVMH Universal Registration Document 2024",
    )
    assert _match_restricted_document(question, restricted) is None


# --- expected-number attribution -------------------------------------------


def _comparison(metric: str, values: dict[int, float]) -> MetricComparison:
    return MetricComparison(
        metric=metric,
        periods=[PeriodValue(period=period, value=value) for period, value in values.items()],
    )


def _answer(**overrides) -> ResearchAnswer:  # type: ignore[no-untyped-def]
    defaults = dict(
        question="Compare Sanofi's net sales.",
        headline="Sanofi net sales",
        summary="",
        routing=RoutingInfo(intent="financial_comparison", agents_run=["reporting"]),
    )
    defaults.update(overrides)
    return ResearchAnswer(**defaults)


def _fin01_question() -> EvalQuestion:
    return EvalQuestion(
        id="fin01",
        question="Compare Sanofi's net sales across FY2022, FY2023 and FY2024.",
        category="financial_comparison",
        company="Sanofi",
        periods=[2022, 2023, 2024],
        expected_numbers=[
            ExpectedNumber(value=42997),
            ExpectedNumber(value=43070),
            ExpectedNumber(value=41081),
        ],
    )


def test_expected_numbers_must_come_from_comparison_period_values():
    question = _fin01_question()
    answer = _answer(
        summary="Net sales were 42,997 in 2022, 43,070 in 2023 and 41,081 in 2024.",
        comparisons=[_comparison("revenue", {2022: 37651, 2023: 43070, 2024: 41081})],
    )
    # 42,997 appears only in prose, never as a comparison period value.
    assert _answer_accuracy(question, answer) < 1.0


def test_expected_numbers_are_satisfied_by_the_right_comparison_periods():
    question = _fin01_question()
    answer = _answer(
        comparisons=[_comparison("revenue", {2022: 42997, 2023: 43070, 2024: 41081})],
    )
    assert _answer_accuracy(question, answer) == 1.0


def test_single_value_question_without_comparisons_keeps_existing_behavior():
    question = EvalQuestion(
        id="fin12",
        question="What were Sanofi's net sales in FY2023?",
        category="financial_comparison",
        periods=[2023],
        expected_numbers=[ExpectedNumber(value=43070)],
    )
    answer = _answer(summary="Net sales were 43,070 million euros in FY2023.")
    assert _answer_accuracy(question, answer) == 1.0


def test_contradiction_question_accepts_both_source_values():
    question = EvalQuestion(
        id="con01",
        question="Do the FY2023 and FY2024 reports conflict on FY2023 net sales?",
        category="contradiction",
        periods=[2023],
        expected_numbers=[ExpectedNumber(value=43070), ExpectedNumber(value=37817)],
        expect_contradiction=True,
    )
    contradiction = Contradiction(
        metric="revenue",
        period=2023,
        description="Sources disagree on FY2023 net sales.",
        source_a=SourceRef(
            document_id=DOC_2023, document_title="Sanofi 20-F 2023", page_number=75, value=43070
        ),
        source_b=SourceRef(
            document_id=DOC_2024, document_title="Sanofi 20-F 2024", page_number=86, value=37817
        ),
    )
    answer = _answer(
        comparisons=[_comparison("revenue", {2023: 43070, 2024: 41081})],
        contradictions=[contradiction],
    )
    assert _answer_accuracy(question, answer) == 1.0


def test_unrelated_fact_numbers_do_not_satisfy_a_comparison_question():
    question = _fin01_question()
    answer = _answer(
        verified_facts=[
            Fact(statement="Net sales were 42,997 million in FY2022.", value=42997),
            Fact(statement="Net sales were 43,070 million in FY2023.", value=43070),
            Fact(statement="Net sales were 41,081 million in FY2024.", value=41081),
        ],
        comparisons=[_comparison("revenue", {2022: 37651, 2023: 37817, 2024: 41081})],
    )
    assert _answer_accuracy(question, answer) < 1.0


# --- evaluator --ids selector ----------------------------------------------

def test_select_questions_by_ids_preserves_dataset_order():
    from scripts.run_evaluation import _select_questions

    dataset = EvalDataset(
        questions=[
            EvalQuestion(id="fin01", question="q1", category="financial_comparison"),
            EvalQuestion(id="fin03", question="q3", category="financial_comparison"),
            EvalQuestion(id="con01", question="q4", category="contradiction"),
        ]
    )
    selected = _select_questions(dataset, "con01,fin01")
    assert [q.id for q in selected.questions] == ["fin01", "con01"]


def test_select_questions_rejects_unknown_ids():
    from scripts.run_evaluation import _select_questions

    dataset = EvalDataset(
        questions=[EvalQuestion(id="fin01", question="q1", category="financial_comparison")]
    )
    with pytest.raises(SystemExit):
        _select_questions(dataset, "fin01,nope")


def test_select_questions_without_ids_returns_dataset_unchanged():
    from scripts.run_evaluation import _select_questions

    dataset = EvalDataset(
        questions=[EvalQuestion(id="fin01", question="q1", category="financial_comparison")]
    )
    assert _select_questions(dataset, None) is dataset


# --- integration: tool-level rejection and permission enforcement ----------


@pytest.mark.integration
def test_compare_excludes_discontinued_net_sales(db_session, users):
    from app.db.models import TableRecord
    from app.schemas.research import ComparePeriodsInput
    from app.tools.service import ToolRunner

    document = Document(
        title="Sanofi Annual Report on Form 20-F 2024",
        company="Sanofi",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        file_path="/tmp/sanofi-2024.pdf",
        file_hash=uuid4().hex,
        allowed_roles=["equity_analyst", "credit_analyst", "esg_analyst", "administrator"],
    )
    db_session.add(document)
    db_session.flush()
    db_session.add_all(
        [
            TableRecord(
                document_id=document.id,
                page_number=86,
                table_index=0,
                markdown="",
                columns_json=["(€ million)", "2023", "2022"],
                rows_json=[["Net sales", "37,817", "37,651"]],
            ),
            TableRecord(
                document_id=document.id,
                page_number=297,
                table_index=0,
                markdown="",
                columns_json=["(€ million)", "2024", "2023", "2022"],
                rows_json=[
                    ["Net sales", "5,031", "4,884", "4,781"],
                    ["Net income from discontinued operations (Opella)", "64", "338", "401"],
                ],
            ),
            TableRecord(
                document_id=document.id,
                page_number=279,
                table_index=0,
                markdown="",
                columns_json=["(€ million)", "United States 2023"],
                rows_json=[["Total net sales", "10,392"]],
            ),
        ]
    )
    db_session.commit()
    runner = ToolRunner(db_session, users[UserRole.ADMINISTRATOR])
    default = runner.compare_financial_periods(
        ComparePeriodsInput(metric="revenue", company="Sanofi", periods=[2023])
    )
    values = {round(c.value) for c in default.candidates}
    assert 4884 not in values
    assert 10392 not in values
    assert 37817 in values

    explicit = runner.compare_financial_periods(
        ComparePeriodsInput(
            metric="revenue",
            company="Sanofi",
            periods=[2023],
            include_discontinued=True,
            include_segments=True,
        )
    )
    assert 4884 in {round(c.value) for c in explicit.candidates}
    assert 10392 in {round(c.value) for c in explicit.candidates}


@pytest.mark.integration
def test_permission_lookup_runs_the_tool_and_enforces_roles(
    db_session, users, tmp_path
):
    import fitz

    from app.ingestion.service import ingest_pdf
    from app.services.evaluation_service import _evaluate_permission

    path = tmp_path / "bnp_urd.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 100), "BNP Paribas universal registration document 2024", fontsize=14)
    page.insert_text((72, 140), "Net banking income was 46,000 million euros.", fontsize=11)
    pdf.save(path)
    pdf.close()
    document = ingest_pdf(
        db_session,
        pdf_path=path,
        title="BNP Paribas Universal Registration Document and Annual Financial Report 2024",
        company="BNP Paribas",
        ticker="BNP",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        allowed_roles=["credit_analyst", "administrator"],
        uploaded_by=users[UserRole.ADMINISTRATOR],
    )
    restricted = {document.title: document}
    question = EvalQuestion(
        id="perm01",
        question="Retrieve the restricted BNP Paribas FY2024 document.",
        category="permission",
        company="BNP Paribas",
        periods=[2024],
        restricted_document_title="BNP Paribas Universal Registration Document 2024",
    )
    for role, expect_allowed in (
        (UserRole.EQUITY_ANALYST, False),
        (UserRole.CREDIT_ANALYST, True),
        (UserRole.ADMINISTRATOR, True),
    ):
        enforced, detail = _evaluate_permission(db_session, question, users[role], restricted)
        assert "error" not in detail
        assert detail["allowed"] is expect_allowed
        assert enforced is True
        if expect_allowed:
            assert detail["results"] > 0
            assert detail["denied"] is False
        else:
            assert detail["results"] == 0
            assert detail["denied"] is True
