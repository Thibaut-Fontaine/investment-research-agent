import pytest

from app.db.models import TableRecord, UserRole
from app.schemas.research import (
    CheckPermissionInput,
    ComparePeriodsInput,
    ExtractTablesInput,
    RetrieveEvidenceInput,
    SearchDocumentsInput,
    VerificationEvidence,
    VerifyClaimInput,
)
from app.tools.service import ToolRunner, tool_schemas

pytestmark = pytest.mark.integration


def _add_table(session, document, rows, columns, page=2):
    table = TableRecord(
        document_id=document.id,
        page_number=page,
        table_index=0,
        caption="Consolidated key figures (in millions of euros)",
        markdown="| Label | 2022 |\n|---|---|\n| Revenue | 41,635 |",
        columns_json=columns,
        rows_json=rows,
    )
    session.add(table)
    session.commit()
    return table


def test_compare_financial_periods_from_tables(db_session, ingested_corpus, users):
    document = ingested_corpus[-1]
    _add_table(
        db_session,
        document,
        [
            ["Revenue", "48,200", "45,000", "41,635"],
            ["Net income", "4,200", "3,900", "3,500"],
        ],
        ["EUR million", "2024", "2023", "2022"],
    )
    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST])
    result = runner.compare_financial_periods(
        ComparePeriodsInput(
            metric="revenue", company="Schneider Electric", periods=[2022, 2023, 2024]
        )
    )
    assert result.periods_with_candidates == [2022, 2023, 2024]
    assert {c.period: c.value for c in result.candidates if c.row_label == "Revenue"} == {
        2022: 41635.0,
        2023: 45000.0,
        2024: 48200.0,
    }
    assert any(t.tool == "compare_financial_periods" and t.success for t in runner.traces)


def test_calculate_variance_tool(db_session, users):
    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST])
    from app.schemas.research import VarianceInput

    result = runner.calculate_variance(VarianceInput(previous_value=41635, current_value=48200))
    assert round(result.percentage_change or 0, 2) == 15.77
    assert result.direction == "increase"


def test_verify_claim_detects_missing_number(db_session, users):
    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST])
    evidence = [
        VerificationEvidence(evidence_id="E1", text="Revenue was 41,635 million euros in 2022.")
    ]
    good = runner.verify_claim(
        VerifyClaimInput(claim="Revenue was 41,635 in FY2022.", evidence=evidence)
    )
    assert good.status == "verified"
    bad = runner.verify_claim(
        VerifyClaimInput(claim="Revenue was 99,999 in FY2022.", evidence=evidence)
    )
    assert bad.status == "partially_supported"
    assert bad.supported is False
    assert "99999" in bad.numbers_missing


def test_verify_qualitative_claim_uses_overlap(db_session, users):
    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST])
    result = runner.verify_claim(
        VerifyClaimInput(
            claim="The company increased its renewable electricity sourcing.",
            evidence=[
                VerificationEvidence(
                    evidence_id="E1",
                    text="The company increased renewable electricity sourcing across all sites.",
                )
            ],
        )
    )
    assert result.status == "verified"


def test_extract_tables_and_permission(db_session, ingested_corpus, users):
    document = ingested_corpus[0]
    _add_table(db_session, document, [["Revenue", "41,635"]], ["Metric", "2022"])
    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST])
    result = runner.extract_tables(ExtractTablesInput(document_id=document.id))
    assert result.count == 1
    assert "Revenue" in result.tables[0]["markdown"]

    document.allowed_roles = [UserRole.CREDIT_ANALYST.value, UserRole.ADMINISTRATOR.value]
    db_session.commit()
    try:
        runner.extract_tables(ExtractTablesInput(document_id=document.id))
    except Exception as exc:
        assert "access" in str(exc).lower()
    else:  # pragma: no cover
        raise AssertionError("expected permission denial")


def test_retrieve_evidence_enforces_rbac(db_session, ingested_corpus, users):
    restricted = ingested_corpus[0]
    restricted.allowed_roles = [UserRole.CREDIT_ANALYST.value, UserRole.ADMINISTRATOR.value]
    db_session.commit()

    equity_runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST])
    denied = equity_runner.retrieve_evidence(
        RetrieveEvidenceInput(document_ids=[restricted.id], query="revenue")
    )
    assert denied.results == []
    assert restricted.id in denied.denied_document_ids

    credit_runner = ToolRunner(db_session, users[UserRole.CREDIT_ANALYST])
    allowed = credit_runner.retrieve_evidence(
        RetrieveEvidenceInput(document_ids=[restricted.id], query="revenue")
    )
    assert allowed.results
    assert allowed.denied_document_ids == []


def test_check_permissions_tool(db_session, ingested_corpus, users):
    restricted = ingested_corpus[0]
    restricted.allowed_roles = [UserRole.CREDIT_ANALYST.value, UserRole.ADMINISTRATOR.value]
    db_session.commit()
    runner = ToolRunner(db_session, users[UserRole.ADMINISTRATOR])
    equity = users[UserRole.EQUITY_ANALYST]
    result = runner.check_document_permissions(
        CheckPermissionInput(user_id=equity.id, document_id=restricted.id)
    )
    assert result.allowed is False
    assert result.required_roles == ["credit_analyst", "administrator"]


def test_search_documents_filters_company(db_session, ingested_corpus, users):
    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST])
    result = runner.search_documents(
        SearchDocumentsInput(
            query="revenue 2022", filters={"company": "Schneider Electric"}, limit=5  # type: ignore[arg-type]
        )
    )
    assert result.results
    assert all(r.company == "Schneider Electric" for r in result.results)


def test_tool_schemas_are_explicit():
    schemas = tool_schemas()
    assert {
        "search_documents",
        "retrieve_evidence",
        "extract_tables",
        "compare_financial_periods",
        "calculate_variance",
        "verify_claim",
        "check_document_permissions",
    } <= set(schemas)
    for schema in schemas.values():
        assert schema["input_schema"]["type"] == "object"
        assert schema["description"]


def test_compare_financial_periods_propagates_source_quality(db_session, ingested_corpus, users):
    document = ingested_corpus[-1]
    _add_table(
        db_session,
        document,
        [["Revenue", "48,200", "45,000", "41,635"]],
        ["EUR million", "2024", "2023", "2022"],
    )
    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST])
    result = runner.compare_financial_periods(
        ComparePeriodsInput(
            metric="revenue", company="Schneider Electric", periods=[2022, 2023, 2024]
        )
    )
    table_rows = [c for c in result.candidates if c.source_kind == "table"]
    assert table_rows
    assert all(c.table_caption for c in table_rows)
    assert all(0.0 < c.confidence <= 1.0 for c in table_rows)
