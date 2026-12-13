"""Regression tests for the Sanofi financial-evaluation remediation.

Root causes pinned here:

* lexical retrieval used an AND tsquery, so a normal question such as
  "net sales in FY2024" matched nothing (``fy2024`` is not a lexeme of the
  corpus) and the dense branch had to carry the query alone;
* unverified or stale derived ``financial_facts`` rows were compared as if they
  were reported figures (the FY2023 net income resolved to an 18.8 tax rate);
* LLM claims that repeated a derived change (73, 0.17%, 4.62%) were stored as
  verified facts although no cited passage states them;
* scientific notation (``3.82263e+06``) was split into three numbers.
"""

import uuid
from uuid import UUID

import pytest
from sqlalchemy import select

from app.agents.context import ResearchContext
from app.agents.llm import NullLLM
from app.agents.nodes import _fact_claim, _select_primary, _validated_llm_claim
from app.agents.planner import CorpusContext
from app.core.config import get_settings
from app.db.models import (
    Chunk,
    Document,
    DocumentStatus,
    DocumentType,
    FinancialFact,
    TableRecord,
    UserRole,
)
from app.retrieval.service import _lexical_stmt, hybrid_search
from app.schemas.evaluation import EvaluationMetrics, QuestionResult
from app.schemas.research import (
    ComparePeriodsInput,
    EvidenceItem,
    Fact,
    MetricComparison,
    PeriodValue,
    SearchFilters,
    Variance,
)
from app.services.evaluation_service import aggregate_metrics
from app.tools.financial import extract_numbers, parse_number
from app.tools.service import ToolRunner

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _document(
    session,
    users,
    *,
    title: str,
    company: str = "Sanofi",
    year: int = 2024,
    doc_type: DocumentType = DocumentType.ANNUAL_REPORT,
) -> Document:
    suffix = uuid.uuid4().hex
    admin = users[UserRole.ADMINISTRATOR]
    document = Document(
        title=title,
        company=company,
        ticker="SAN",
        doc_type=doc_type,
        fiscal_year=year,
        source_url=f"https://example.com/{suffix}.pdf",
        file_path=f"/tmp/{suffix}.pdf",
        file_hash=suffix,
        status=DocumentStatus.READY,
        allowed_roles=UserRole.all_values(),
        uploaded_by=admin.id,
    )
    session.add(document)
    session.flush()
    return document


def _chunk(
    session, document: Document, page: int, content: str, index: int = 0, *, embed: bool = True
) -> Chunk:
    from app.ingestion.embeddings import get_embedder

    chunk = Chunk(
        document_id=document.id,
        page_number=page,
        chunk_index=index,
        kind="text",
        content=f"[{document.company} — {document.title} — page {page}] {content}",
        embedding=get_embedder().embed_query(content) if embed else None,
        token_count=len(content.split()),
    )
    session.add(chunk)
    session.flush()
    return chunk


@pytest.fixture
def sanofi_pages(db_session, users) -> dict:
    """Three Sanofi 20-F pages holding the reported net sales per fiscal year.

    Dense embeddings are deliberately absent: only focal companies get dense
    vectors at ingestion, so lexical retrieval must carry these pages alone.
    """
    documents: dict[int, Document] = {}
    pages: dict[int, int] = {}
    prose = {
        2022: (
            67,
            "Our net sales for 2022 amounted to €42,997 million, an increase of "
            "13.9% from 2021. At constant exchange rates net sales rose by 7.0%.",
            "Our principal manufacturing sites are described below; headcount and "
            "industrial capacity are unchanged.",
        ),
        2023: (
            63,
            "Our net sales for 2023 amounted to €43,070 million, an increase of "
            "0.2% on a reported basis. Exchange-rate movements reduced sales.",
            "Research and development expenses grew while industrial sites were "
            "consolidated in Europe.",
        ),
        2024: (
            67,
            "Our net sales for 2024 amounted to €41,081 million, a decrease of "
            "4.6% on a reported basis. Dupixent sales continued to grow.",
            "The group employed 91,000 people and operated 80 industrial sites "
            "at the end of the period.",
        ),
    }
    for year, (page, sales_text, distractor) in prose.items():
        document = _document(
            db_session,
            users,
            title=f"Sanofi Annual Report on Form 20-F {year}",
            year=year,
        )
        _chunk(db_session, document, page, sales_text, embed=False)
        _chunk(db_session, document, page + 100, distractor, embed=False)
        documents[year] = document
        pages[year] = page
    db_session.commit()
    return {"documents": documents, "pages": pages}


# ---------------------------------------------------------------------------
# 1. Lexical retrieval
# ---------------------------------------------------------------------------


def test_normalize_query_terms_drops_interrogatives_and_expands_fy():
    from app.retrieval.service import normalize_query_terms

    terms = normalize_query_terms("What were Sanofi's net sales in FY2024?")
    assert "2024" in terms
    assert "fy2024" not in terms
    assert {"sanofi", "net", "sales"} <= set(terms)
    assert not {"what", "were", "in"} & set(terms)
    # The fiscal-year spelling variants collapse onto the same year token.
    for spelling in ("FY2022", "FY 2022", "F.Y. 2022", "fiscal year 2022"):
        assert "2022" in normalize_query_terms(f"Compare {spelling} revenue")


@pytest.mark.integration
def test_and_query_misses_but_or_query_finds_fiscal_year_page(
    db_session, users, sanofi_pages
):
    from app.retrieval.service import _lexical_or_stmt

    user = users[UserRole.EQUITY_ANALYST]
    filters = SearchFilters(company="Sanofi")
    query = "What were Sanofi's net sales in FY2024?"

    and_rows = db_session.execute(
        _lexical_stmt(user, query, filters).limit(40)
    ).all()
    assert and_rows == [], "the FY2024 lexeme should defeat an AND tsquery"

    or_stmt = _lexical_or_stmt(user, query, filters)
    assert or_stmt is not None
    or_rows = db_session.execute(or_stmt.limit(40)).all()
    pages = {(row[1].fiscal_year, row[0].page_number) for row in or_rows}
    assert (2024, 67) in pages


@pytest.mark.integration
def test_or_fallback_prefers_full_term_coverage(db_session, users):
    """A page covering every term beats one that merely repeats a few terms."""
    from app.retrieval.service import _lexical_or_rows

    user = users[UserRole.EQUITY_ANALYST]
    # The title carries no year, so only the chunk body can supply "2024".
    document = _document(db_session, users, title="Sanofi Annual Report", year=2024)
    _chunk(
        db_session,
        document,
        90,
        "Net sales net sales net sales net sales by product line and geography.",
        embed=False,
    )
    complete = _chunk(
        db_session,
        document,
        67,
        "Our net sales for 2024 amounted to 41,081 million euros.",
        embed=False,
    )
    db_session.commit()

    rows = _lexical_or_rows(
        db_session, user, "Sanofi net sales in FY2024", SearchFilters(company="Sanofi"), 10
    )
    assert rows
    assert rows[0][0].id == complete.id


@pytest.mark.integration
def test_net_sales_query_returns_the_right_fiscal_year_page(
    db_session, users, sanofi_pages
):
    user = users[UserRole.EQUITY_ANALYST]
    for year, page in sanofi_pages["pages"].items():
        results, _, _ = hybrid_search(
            db_session,
            user,
            f"Sanofi net sales in FY{year}",
            filters=SearchFilters(company="Sanofi"),
            limit=5,
        )
        pages = [(r.fiscal_year, r.page_number) for r in results]
        assert (year, page) in pages, f"FY{year} page {page} missing from {pages}"


# ---------------------------------------------------------------------------
# 2. Fact hygiene
# ---------------------------------------------------------------------------


def _fact(
    session,
    document: Document,
    *,
    period: int,
    value: float,
    verified: bool,
    label: str = "Net income",
    quote: str = "Net income attributable to equity holders of Sanofi",
    page: int = 78,
) -> FinancialFact:
    fact = FinancialFact(
        company="Sanofi",
        metric="net_income",
        metric_label=label,
        period=period,
        value=value,
        unit="million",
        document_id=document.id,
        page_number=page,
        quote=quote,
        source_kind="table",
        verified=verified,
    )
    session.add(fact)
    return fact


@pytest.mark.integration
def test_unverified_fact_is_ignored_by_the_comparison(db_session, users):
    admin = users[UserRole.ADMINISTRATOR]
    document = _document(db_session, users, title="Sanofi 20-F 2023", year=2023)
    _fact(db_session, document, period=2023, value=5400, verified=True, page=78)
    _fact(
        db_session,
        document,
        period=2023,
        value=18.8,
        verified=False,
        page=82,
        quote="Effective tax rate based on business net income (non-IFRS) | 2023 | 18.8",
    )
    db_session.commit()

    tool = ToolRunner(db_session, admin)
    result = tool.compare_financial_periods(
        ComparePeriodsInput(metric="net income", company="Sanofi", periods=[2023])
    )
    values = [c.value for c in result.candidates]
    assert 5400 in values
    assert 18.8 not in values


@pytest.mark.integration
def test_verified_tax_rate_fact_is_never_used_as_net_income(db_session, users):
    """A stale row can be marked verified by an older build; it must still go."""
    admin = users[UserRole.ADMINISTRATOR]
    document = _document(db_session, users, title="Sanofi 20-F 2023", year=2023)
    _fact(
        db_session,
        document,
        period=2023,
        value=18.8,
        verified=True,
        page=82,
        quote="Effective tax rate based on business net income (non-IFRS) | 2023 | 18.8",
    )
    db_session.commit()

    tool = ToolRunner(db_session, admin)
    result = tool.compare_financial_periods(
        ComparePeriodsInput(metric="net income", company="Sanofi", periods=[2023])
    )
    assert 18.8 not in [c.value for c in result.candidates]


@pytest.mark.integration
def test_tax_rate_row_is_not_saved_as_net_income(db_session, users):
    admin = users[UserRole.ADMINISTRATOR]
    document = _document(db_session, users, title="Sanofi 20-F 2023", year=2023)
    db_session.commit()
    tool = ToolRunner(db_session, admin)

    rejected = tool.save_fact(
        company="Sanofi",
        metric="net income",
        period=2023,
        value=18.8,
        unit=None,
        currency=None,
        document_id=document.id,
        page_number=82,
        quote="Effective tax rate based on business net income (non-IFRS) | 2023 | 18.8",
    )
    assert rejected is None

    saved = tool.save_fact(
        company="Sanofi",
        metric="net income",
        period=2023,
        value=5400,
        unit="million",
        currency="EUR",
        document_id=document.id,
        page_number=78,
        quote="Net income attributable to equity holders of Sanofi | 2023 | 5,400",
    )
    assert saved is not None and saved.verified is True
    db_session.commit()
    values = [f.value for f in db_session.scalars(select(FinancialFact)).all()]
    assert values == [5400]


@pytest.mark.integration
def test_fy2023_net_income_resolves_to_reported_figure(db_session, users):
    """5,400, not 18.8 (tax rate) nor 5,436 (total equity movement)."""
    admin = users[UserRole.ADMINISTRATOR]
    document = _document(db_session, users, title="Sanofi 20-F 2023", year=2023)
    table = TableRecord(
        document_id=document.id,
        page_number=78,
        table_index=0,
        caption="Consolidated income statement (EUR million)",
        markdown=(
            "| EUR million | 2024 | 2023 | 2022 |\n"
            "|---|---|---|---|\n"
            "| Net income | 5,618 | 5,436 | 8,484 |\n"
            "| Net income attributable to equity holders of Sanofi | 5,560 | 5,400 | 8,371 |"
        ),
        columns_json=["EUR million", "2024", "2023", "2022"],
        rows_json=[
            ["Net income", "5,618", "5,436", "8,484"],
            [
                "Net income attributable to equity holders of Sanofi",
                "5,560",
                "5,400",
                "8,371",
            ],
        ],
    )
    db_session.add(table)
    _fact(
        db_session,
        document,
        period=2023,
        value=18.8,
        verified=False,
        page=82,
        quote="Effective tax rate based on business net income (non-IFRS) | 2023 | 18.8",
    )
    db_session.commit()

    tool = ToolRunner(db_session, admin)
    result = tool.compare_financial_periods(
        ComparePeriodsInput(
            metric="net income attributable to equity holders",
            company="Sanofi",
            periods=[2022, 2023, 2024],
        )
    )
    question = "What was Sanofi's net income attributable to equity holders in FY2023?"
    selected = {
        period: _select_primary(result.candidates, period, question, "net_income")
        for period in (2022, 2023, 2024)
    }
    assert selected[2023] is not None and selected[2023].value == 5400
    assert selected[2022] is not None and selected[2022].value == 8371
    assert selected[2024] is not None and selected[2024].value == 5560


@pytest.mark.integration
def test_derived_facts_cache_is_cleared_for_a_run(db_session, users):
    from app.services.evaluation_service import reset_derived_facts

    document = _document(db_session, users, title="Sanofi 20-F 2023", year=2023)
    _fact(db_session, document, period=2023, value=5400, verified=True)
    db_session.commit()

    assert reset_derived_facts(db_session) == 1
    assert db_session.scalars(select(FinancialFact)).all() == []


# ---------------------------------------------------------------------------
# 3. Derived calculations must not be reported as verified facts
# ---------------------------------------------------------------------------


def _ctx(db_session, user) -> ResearchContext:
    return ResearchContext(
        db=db_session,
        user=user,
        settings=get_settings(),
        llm=NullLLM(),
        corpus=CorpusContext(companies={"Sanofi": [2024]}, doc_types=[]),
        tool=ToolRunner(db_session, user),
    )


def _evidence(ctx: ResearchContext, year: int, text: str) -> EvidenceItem:
    return ctx.add_evidence(
        EvidenceItem(
            chunk_id=uuid.uuid4(),
            document_id=UUID("00000000-0000-0000-0000-000000000001"),
            document_title=f"Sanofi 20-F {year}",
            company="Sanofi",
            doc_type=DocumentType.ANNUAL_REPORT,
            fiscal_year=year,
            page_number=67,
            kind="text",
            excerpt=text,
            score=0.0,
        )
    )


def _comparison(ids: list[str]) -> MetricComparison:
    return MetricComparison(
        metric="revenue",
        periods=[
            PeriodValue(period=2022, value=42997, unit="million", evidence_ids=[ids[0]]),
            PeriodValue(period=2023, value=43070, unit="million", evidence_ids=[ids[1]]),
        ],
        changes=[
            Variance(
                from_period=2022,
                to_period=2023,
                absolute_change=73,
                percentage_change=0.17,
                direction="increase",
                formula="((current - previous) / |previous|) * 100",
            )
        ],
    )


@pytest.mark.integration
def test_llm_claim_repeating_a_derived_change_is_a_calculation(db_session, users):
    ctx = _ctx(db_session, users[UserRole.EQUITY_ANALYST])
    first = _evidence(ctx, 2022, "Our net sales for 2022 amounted to €42,997 million.")
    second = _evidence(ctx, 2023, "Our net sales for 2023 amounted to €43,070 million.")
    comparisons = [_comparison([first.evidence_id or "", second.evidence_id or ""])]
    facts = [
        Fact(
            statement="Net sales in FY2022 was 42,997 million.",
            metric="revenue",
            period=2022,
            value=42997,
            evidence_ids=[first.evidence_id or ""],
            status="verified",
        )
    ]

    claim = _validated_llm_claim(
        {
            "text": (
                "Net sales increased by 73 million, or 0.17%, between FY2022 "
                "and FY2023."
            ),
            "evidence_ids": [first.evidence_id, second.evidence_id],
            "type": "fact",
        },
        ctx,
        facts,
        comparisons,
    )
    assert claim is not None
    assert claim.status == "calculation"

    reported = _validated_llm_claim(
        {
            "text": "Net sales were 42,997 million in FY2022.",
            "evidence_ids": [first.evidence_id],
            "type": "fact",
        },
        ctx,
        facts,
        comparisons,
    )
    assert reported is not None
    assert reported.status == "verified"


# ---------------------------------------------------------------------------
# 4. Scientific notation and large-value formatting
# ---------------------------------------------------------------------------


def test_parse_number_reads_scientific_notation():
    assert parse_number("3.82263e+06") == 3822630
    assert parse_number("3.82263E+06") == 3822630
    assert parse_number("1e6") == 1000000
    assert extract_numbers("Emissions reached 3.82263e+06 tCO2e.") == [3822630]


@pytest.mark.integration
def test_large_integer_fact_claims_use_thousands_separators():
    from app.schemas.research import FactCandidate

    candidate = FactCandidate(
        period=2024,
        value=3822627,
        unit="tCO2e",
        document_id=UUID("00000000-0000-0000-0000-000000000001"),
        document_title="2024 Sustainability Statement",
        document_fiscal_year=2024,
        row_label="Scope 3 emissions",
        page_number=38,
        quote="Scope 3 emissions 3,822,627",
    )
    claim = _fact_claim("scope3_emissions", 2024, candidate)
    assert "3,822,627" in claim


# ---------------------------------------------------------------------------
# 6. Unexercised metrics are reported honestly
# ---------------------------------------------------------------------------


def test_unexercised_metrics_are_none_not_zero():
    results = [
        QuestionResult(
            question_id="fin06",
            question="What were Sanofi's net sales in FY2024?",
            category="financial_comparison",
            passed=True,
            metrics={"recall_at_k": 1.0, "answer_accuracy": 1.0},
            failures=[],
            details={},
        )
    ]
    metrics = aggregate_metrics(results)
    assert isinstance(metrics, EvaluationMetrics)
    assert metrics.recall_at_k == 1.0
    assert metrics.permission_enforcement is None
    assert metrics.contradiction_detection is None


# ---------------------------------------------------------------------------
# 7. Citations must show the number they support
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_citation_excerpt_keeps_the_number_it_supports(db_session, users):
    """A table excerpt long enough to support a figure must not be clipped away.

    The FY2022/FY2023/FY2024 net income rows sit past the first 1,200 characters
    of the 2024 report's income-statement table. A citation truncated there
    cites a page that, as quoted, does not contain the figure it supports, so
    faithfulness is scored as unsupported even though the page is correct.
    """
    from app.agents.nodes import _citation

    padding = "".join(f"| Filler line {index} | 1,{index:03d} |\n" for index in range(60))
    table = (
        "| (€ million) | 2024 | 2023 | 2022 |\n|---|---|---|---|\n"
        + padding
        + "| Net income attributable to equity holders of Sanofi | 5,560 | 5,400 | 8,371 |\n"
    )
    assert table.index("8,371") > 1200
    evidence = EvidenceItem(
        chunk_id=uuid.uuid4(),
        document_id=UUID("00000000-0000-0000-0000-000000000001"),
        document_title="Sanofi Annual Report on Form 20-F 2024",
        company="Sanofi",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        page_number=86,
        kind="table",
        excerpt=table,
        score=0.0,
    )
    citation = _citation(evidence)
    assert "8,371" in citation.excerpt
    assert "5,400" in citation.excerpt


# ---------------------------------------------------------------------------
# 8. A headcount fact cannot come from an audit-count row
# ---------------------------------------------------------------------------


def test_headcount_fact_from_an_audit_row_is_rejected():
    from app.tools.service import _plausible_fact

    audit_row = (
        "Number of internal HSE audits, including Biosafety Number of auditors trained "
        "Number of employees who have performed an HSE training | 36 | 41"
    )
    assert _plausible_fact("employees", "Employees", audit_row) is False
    assert (
        _plausible_fact(
            "employees", "Employees", "≈ 91,000 EMPLOYEES | December 31, 2022 | 91,000"
        )
        is True
    )
