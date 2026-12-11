"""Regression tests for the correctness review follow-up.

Five independent defects are pinned here:

* contradiction detection only rescaled raw<->million values, so any other
  scale mix (raw<->billion, thousand<->billion, tCO2e<->raw) silently dropped
  real contradictions;
* the "verbatim" table citation gate reused the 1% verification tolerance, so
  a near value could be confirmed against the stored page text;
* answer citations had no defence-in-depth document access check;
* company filters used ``ilike`` with user-controlled wildcards;
* primary selection and answer confidence had non-deterministic / inconsistent
  fallbacks.
"""

import json
from uuid import UUID, uuid4

import pytest

from app.agents.context import ResearchContext
from app.agents.llm import NullLLM
from app.agents.nodes import (
    _candidate_evidence,
    _confidence,
    _detect_numeric_contradictions,
    _select_primary,
    _text_contains_value,
)
from app.agents.planner import CorpusContext
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.db.models import (
    Chunk,
    Document,
    DocumentStatus,
    DocumentType,
    TableRecord,
    UserRole,
)
from app.ingestion.service import ingest_pdf
from app.schemas.research import (
    ComparePeriodsInput,
    Contradiction,
    FactCandidate,
    SourceRef,
)
from app.services.research_service import ask_question
from app.tools.service import ToolRunner


def _candidate(
    value: float,
    unit: str | None,
    *,
    doc: int = 1,
    title: str | None = None,
    label: str = "Revenue",
    currency: str | None = "EUR",
    period: int = 2022,
    **overrides,
) -> FactCandidate:
    base = dict(
        period=period,
        value=value,
        unit=unit,
        currency=currency,
        document_id=UUID(f"00000000-0000-0000-0000-00000000000{doc}"),
        document_title=title or f"Reporting document {doc}",
        document_doc_type=DocumentType.ANNUAL_REPORT,
        document_fiscal_year=period,
        row_label=label,
        page_number=10,
        quote="",
        source_kind="text",
        verified=True,
    )
    base.update(overrides)
    return FactCandidate(**base)  # type: ignore[arg-type]


def _contradictions(*candidates: FactCandidate) -> list[Contradiction]:
    return _detect_numeric_contradictions({"revenue": list(candidates)})


# ---------------------------------------------------------------------------
# 1. Contradiction values must be compared across every unit scale
# ---------------------------------------------------------------------------


def test_raw_value_equal_to_billion_scaled_value_is_not_a_contradiction():
    raw = _candidate(41635, None)
    billions = _candidate(41.6, "billion", doc=2)
    assert _contradictions(raw, billions) == []


def test_raw_value_against_million_scaled_value_contradicts():
    raw = _candidate(1000, None)
    million = _candidate(1, "million", doc=2)
    contradictions = _contradictions(raw, million)
    assert len(contradictions) == 1
    assert {contradictions[0].source_a.value, contradictions[0].source_b.value} == {
        1000.0,
        1.0,
    }


def test_thousand_and_million_scales_are_commensurate():
    # 1,000 thousand == 1 million: same quantity, so no contradiction.
    thousands = _candidate(1000, "thousand")
    million = _candidate(1, "million", doc=2)
    assert _contradictions(thousands, million) == []


def test_thousand_scaled_value_against_billion_scale_contradicts():
    # 1,000 thousand is 1 million, three orders of magnitude below 1 billion.
    thousands = _candidate(1000, "thousand")
    billion = _candidate(1, "billion", doc=2)
    contradictions = _contradictions(thousands, billion)
    assert len(contradictions) == 1
    assert contradictions[0].relative_difference == pytest.approx(0.999, abs=0.001)


def test_absolute_unit_against_unitless_value_contradicts():
    # tCO2e vs a row whose unit was lost must still be compared, not skipped.
    tonnes = _candidate(
        450361, "tCO2e", currency=None, label="Total Scope 1 & 2 (market-based)"
    )
    unitless = _candidate(
        423222,
        None,
        doc=2,
        currency=None,
        label="Total Scope 1 and 2 (market based)",
        document_doc_type=DocumentType.ESG_REPORT,
    )
    contradictions = _detect_numeric_contradictions(
        {"scope1_2_emissions": [tonnes, unitless]}
    )
    assert len(contradictions) == 1
    assert contradictions[0].relative_difference == pytest.approx(0.0603, abs=0.001)


def test_percent_is_never_compared_with_an_absolute_value():
    share = _candidate(12.0, "percent")
    absolute = _candidate(12.0, None, doc=2)
    assert _contradictions(share, absolute) == []


def test_same_scale_values_still_contradict():
    a = _candidate(43070, "million")
    b = _candidate(37817, "million", doc=2)
    contradictions = _contradictions(a, b)
    assert len(contradictions) == 1
    assert {contradictions[0].source_a.value, contradictions[0].source_b.value} == {
        43070.0,
        37817.0,
    }


# ---------------------------------------------------------------------------
# 2. The "verbatim" citation gate must require an exact value
# ---------------------------------------------------------------------------


def test_verbatim_gate_rejects_a_one_percent_near_value():
    assert not _text_contains_value("Net sales 41,100 million euros", 41081)


def test_verbatim_gate_accepts_the_exact_stored_value():
    assert _text_contains_value("Net sales 41,081 million euros", 41081)
    # Merged layout cell: the percentage suffix must not hide the amount.
    assert _text_contains_value("| Net sales | 41,081 100.0% |", 41081)


def _add_table_source(
    db_session,
    user,
    *,
    title: str,
    prose: str,
    markdown: str,
    columns: list,
    rows: list,
    allowed_roles: list[str] | None = None,
) -> tuple[Document, Chunk, TableRecord]:
    document = Document(
        title=title,
        company="Sanofi",
        ticker="SAN",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        file_path=f"/tmp/{uuid4().hex}.pdf",
        file_hash=uuid4().hex,
        page_count=1,
        status=DocumentStatus.READY,
        allowed_roles=allowed_roles or UserRole.all_values(),
        uploaded_by=user.id,
    )
    db_session.add(document)
    db_session.flush()
    chunk = Chunk(
        document_id=document.id,
        page_number=67,
        chunk_index=0,
        kind="text",
        content=prose,
        token_count=len(prose.split()),
    )
    db_session.add(chunk)
    db_session.flush()
    table = TableRecord(
        document_id=document.id,
        page_number=67,
        table_index=0,
        caption=markdown.splitlines()[0],
        markdown=markdown,
        columns_json=columns,
        rows_json=rows,
        chunk_id=chunk.id,
    )
    db_session.add(table)
    db_session.commit()
    return document, chunk, table


def _ctx(db_session, user, **overrides) -> ResearchContext:
    base = dict(
        db=db_session,
        user=user,
        settings=get_settings(),
        llm=NullLLM(),
        corpus=CorpusContext(companies={"Sanofi": [2024]}, doc_types=[]),
        tool=ToolRunner(db_session, user),
    )
    base.update(overrides)
    return ResearchContext(**base)


@pytest.mark.integration
def test_near_value_cannot_be_confirmed_from_the_stored_table(db_session, users):
    admin = users[UserRole.ADMINISTRATOR]
    document, chunk, table = _add_table_source(
        db_session,
        admin,
        title="Sanofi Annual Report on Form 20-F 2024",
        prose="Sanofi consolidated net sales are presented in the table below.",
        markdown="| EUR million | 2024 |\n|---|---|\n| Net sales | 41,100 |",
        columns=["EUR million", "2024"],
        rows=[["Net sales", "41,081"]],
    )
    ctx = _ctx(db_session, admin)
    candidate = FactCandidate(
        period=2024,
        value=41081,
        unit="million",
        currency="EUR",
        document_id=document.id,
        document_title=document.title,
        document_fiscal_year=2024,
        row_label="Net sales",
        page_number=67,
        quote="Net sales 41,081",
        table_id=table.id,
        chunk_id=chunk.id,
        source_kind="table",
        verified=True,
    )
    assert _candidate_evidence(ctx, candidate) is None
    assert ctx.evidence == []


@pytest.mark.integration
def test_exact_value_is_confirmed_from_the_stored_table(db_session, users):
    admin = users[UserRole.ADMINISTRATOR]
    document, chunk, table = _add_table_source(
        db_session,
        admin,
        title="Sanofi Annual Report on Form 20-F 2024",
        prose="Sanofi consolidated net sales are presented in the table below.",
        markdown="| EUR million | 2024 |\n|---|---|\n| Net sales | 41,081 |",
        columns=["EUR million", "2024"],
        rows=[["Net sales", "41,081"]],
    )
    ctx = _ctx(db_session, admin)
    candidate = FactCandidate(
        period=2024,
        value=41081,
        unit="million",
        currency="EUR",
        document_id=document.id,
        document_title=document.title,
        document_fiscal_year=2024,
        row_label="Net sales",
        page_number=67,
        quote="Net sales 41,081",
        table_id=table.id,
        chunk_id=chunk.id,
        source_kind="table",
        verified=True,
    )
    evidence = _candidate_evidence(ctx, candidate)
    assert evidence is not None
    assert "41,081" in evidence.excerpt


# ---------------------------------------------------------------------------
# 3. Restricted documents must never reach answer citations
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_candidate_evidence_denies_a_restricted_document(db_session, users):
    credit = users[UserRole.CREDIT_ANALYST]
    document, chunk, table = _add_table_source(
        db_session,
        users[UserRole.ADMINISTRATOR],
        title="BNP Paribas Credit Review 2024 (restricted)",
        prose="BNP Paribas revenue 41,635 million euros.",
        markdown="| EUR million | 2024 |\n|---|---|\n| Revenue | 41,635 |",
        columns=["EUR million", "2024"],
        rows=[["Revenue", "41,635"]],
        allowed_roles=[UserRole.CREDIT_ANALYST.value, UserRole.ADMINISTRATOR.value],
    )
    ctx = _ctx(db_session, users[UserRole.EQUITY_ANALYST])
    candidate = FactCandidate(
        period=2024,
        value=41635,
        unit="million",
        currency="EUR",
        document_id=document.id,
        document_title=document.title,
        document_fiscal_year=2024,
        row_label="Revenue",
        page_number=67,
        quote="Revenue 41,635",
        table_id=table.id,
        chunk_id=chunk.id,
        source_kind="table",
        verified=True,
    )
    assert _candidate_evidence(ctx, candidate) is None
    assert ctx.evidence == []

    # The same candidate is accepted for a role that may read the document.
    credit_ctx = _ctx(db_session, credit)
    assert _candidate_evidence(credit_ctx, candidate) is not None


@pytest.mark.integration
def test_restricted_document_never_appears_in_answer_citations(
    db_session, users, synthetic_pdfs
):
    restricted = ingest_pdf(
        db_session,
        pdf_path=synthetic_pdfs[2024],
        title="BNP Paribas Credit Review 2024 (restricted)",
        company="BNP Paribas",
        ticker="BNP",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        allowed_roles=[UserRole.CREDIT_ANALYST.value, UserRole.ADMINISTRATOR.value],
        uploaded_by=users[UserRole.ADMINISTRATOR],
    )
    answer = ask_question(
        db_session,
        users[UserRole.EQUITY_ANALYST],
        "Compare BNP Paribas revenue across FY2023 and FY2024.",
    ).answer
    assert answer is not None
    assert restricted.id not in {c["document_id"] for c in answer["citations"]}
    assert restricted.title not in json.dumps(answer)
    assert all(
        citation["document_id"] != restricted.id for citation in answer["citations"]
    )


# ---------------------------------------------------------------------------
# 4. Low-priority hardening
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_company_filter_rejects_like_wildcards(db_session, users, ingested_corpus):
    runner = ToolRunner(db_session, users[UserRole.ADMINISTRATOR])
    for company in ("Schneider%", "Schneider_Electric", "Schneider Electric%"):
        with pytest.raises(AppError):
            runner.compare_financial_periods(
                ComparePeriodsInput(metric="revenue", company=company, periods=[2024])
            )


@pytest.mark.integration
def test_company_filter_is_an_exact_case_insensitive_match(
    db_session, users, ingested_corpus
):
    document = ingested_corpus[-1]
    db_session.add(
        TableRecord(
            document_id=document.id,
            page_number=2,
            table_index=0,
            caption="Consolidated key figures (in millions of euros)",
            markdown="| Label | 2024 |\n|---|---|\n| Revenue | 48,200 |",
            columns_json=["EUR million", "2024"],
            rows_json=[["Revenue", "48,200"]],
        )
    )
    db_session.commit()
    runner = ToolRunner(db_session, users[UserRole.ADMINISTRATOR])
    exact = runner.compare_financial_periods(
        ComparePeriodsInput(metric="revenue", company="schneider electric", periods=[2024])
    )
    assert exact.candidates
    assert all(c.document_title.startswith("Schneider Electric") for c in exact.candidates)

    partial = runner.compare_financial_periods(
        ComparePeriodsInput(metric="revenue", company="Schneider", periods=[2024])
    )
    assert partial.candidates == []


def test_selector_tie_break_is_deterministic():
    low = _candidate(
        41635, "million", chunk_id=UUID("00000000-0000-0000-0000-00000000000a")
    )
    high = _candidate(
        41635, "million", chunk_id=UUID("00000000-0000-0000-0000-00000000000b")
    )
    assert _select_primary([high, low], 2022, "revenue", "revenue") is low
    assert _select_primary([low, high], 2022, "revenue", "revenue") is low


def _contradiction() -> Contradiction:
    ref = SourceRef(
        document_id=UUID("00000000-0000-0000-0000-000000000001"),
        document_title="Annual Report 2022",
        page_number=10,
    )
    return Contradiction(
        metric="revenue",
        period=2022,
        description="Sources disagree.",
        source_a=ref,
        source_b=ref.model_copy(
            update={"document_id": UUID("00000000-0000-0000-0000-000000000002")}
        ),
    )


def test_confidence_applies_contradiction_penalty_without_verified_facts():
    assert _confidence([], [], False, True) == 0.2
    assert _confidence([], [_contradiction()], False, True) == 0.15
    assert _confidence([], [_contradiction()] * 3, False, True) == 0.1
