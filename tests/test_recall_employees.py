"""Regressions for dense retrieval input and employee headcount plausibility.

Pinned here:

* the dense branch must embed the normalized significant terms, not the raw
  question. ``433edfe`` switched to the raw question and recall@5 fell from
  0.7941 to 0.5392 on the final benchmark;
* a flattened 20-F row whose label cell holds every line and whose value cell
  holds every figure ("Employee-related liabilities ... | 420 2,158 ...") is a
  liability table, not a headcount. Label scoring alone read the 420 as
  Sanofi's FY2022 employees.

The retrieval test seeds a scratch corpus from real page text in the evaluation
database (read-only) when that database is available, so it stays deterministic
and skips where no corpus has been ingested.
"""

import os
import uuid

import pytest
from sqlalchemy import select

from app.core.config import get_settings
from app.db.models import (
    Chunk,
    Document,
    DocumentStatus,
    DocumentType,
    FinancialFact,
    UserRole,
)
from app.ingestion.embeddings import get_embedder
from app.retrieval.service import hybrid_search
from app.schemas.research import SearchFilters
from app.tools.financial import (
    candidates_from_table,
    metric_aliases,
    plausible_value,
)
from app.tools.service import ToolRunner

#: The evaluation corpus (public reports) lives in the development database.
EVAL_DATABASE_URL = os.environ.get(
    "EVAL_DATABASE_URL", "postgresql://invest:invest@localhost:5434/invest"
)


def _eval_page_rows(fiscal_year: int) -> list[tuple[int, int, str]]:
    """Chunks of Sanofi's annual report for ``fiscal_year`` from the real corpus.

    Returns ``(page_number, chunk_index, content)``. Skips when the evaluation
    database is unreachable or holds no rows for that report.
    """
    try:
        import psycopg2
    except ImportError:  # pragma: no cover - psycopg2 ships with the project
        pytest.skip("psycopg2 is unavailable")
    try:
        connection = psycopg2.connect(EVAL_DATABASE_URL)
    except Exception:  # pragma: no cover - environment dependent
        pytest.skip("evaluation database is unavailable")
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT c.page_number, c.chunk_index, c.content
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.company = 'Sanofi'
                  AND d.doc_type = 'annual_report'
                  AND d.fiscal_year = %s
                ORDER BY c.page_number, c.chunk_index
                """,
                (fiscal_year,),
            )
            rows = [(int(page), int(index), str(content)) for page, index, content in cursor]
    finally:
        connection.close()
    if not rows:
        pytest.skip(f"no Sanofi FY{fiscal_year} annual report rows in the evaluation database")
    return rows


@pytest.mark.integration
def test_expected_fiscal_year_page_is_in_the_top_five(db_session, users):
    """Normalized dense input must keep the reporting page in the top five.

    Raw question embeddings include interrogatives and an unfamiliar "FY2022"
    token, which pushed the FY2022 net-sales table page out of the fused top
    five. With the normalized terms ("sanofi net sales 2022") the same real
    page ranks in.
    """
    question = "What were Sanofi's net sales in FY2022?"
    fiscal_year, page_number = 2022, 67
    rows = _eval_page_rows(fiscal_year)
    user = users[UserRole.EQUITY_ANALYST]
    # Deterministic ids: exact distance ties are broken by chunk id, so random
    # UUIDs would make the fused ranking (and this test) flaky.
    namespace = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
    document = Document(
        id=uuid.uuid5(namespace, f"document-{fiscal_year}"),
        title=f"Sanofi Annual Report on Form 20-F {fiscal_year}",
        company="Sanofi",
        ticker="SAN",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=fiscal_year,
        source_url=f"https://example.com/sanofi-{fiscal_year}.pdf",
        file_path=f"/tmp/sanofi-{fiscal_year}.pdf",
        file_hash=f"eval-sanofi-{fiscal_year}",
        page_count=max(page for page, _, _ in rows),
        status=DocumentStatus.READY,
        uploaded_by=user.id,
        allowed_roles=[UserRole.EQUITY_ANALYST.value],
    )
    db_session.add(document)
    db_session.flush()
    embedder = get_embedder(get_settings())
    vectors = embedder.embed_documents([content for _, _, content in rows])
    db_session.add_all(
        Chunk(
            id=uuid.uuid5(namespace, f"{fiscal_year}-{page}-{index}"),
            document_id=document.id,
            page_number=page,
            chunk_index=index,
            kind="text",
            content=content,
            token_count=len(content) // 4,
            embedding=vector,
        )
        for (page, index, content), vector in zip(rows, vectors, strict=True)
    )
    db_session.commit()

    results, _, _ = hybrid_search(
        db_session,
        user,
        question,
        filters=SearchFilters(company="Sanofi"),
        limit=5,
    )
    retrieved = [(result.fiscal_year, result.page_number) for result in results]
    assert (fiscal_year, page_number) in retrieved, f"{question} retrieved {retrieved}"


# ---------------------------------------------------------------------------
# Employees: a value plausibility guard, not just label scoring
# ---------------------------------------------------------------------------

#: The flattened FY2022 20-F page 261 row, verbatim: every label lives in the
#: first cell and every figure in the next one. "420" is the FY2022 taxes
#: payable line that label scoring once read as a headcount.
_FLATTENED_LIABILITY_ROW = [
    (
        "Taxes payable, other than corporate income taxes "
        "Employee-related liabilities "
        "Restructuring provisions (see Note D.19.2.) "
        "Interest rate derivatives (see Note D.20.) "
        "Currency derivatives (see Note D.20.) "
        "Equity derivatives (see Note D.20.) "
        "Amounts payable for acquisitions of non-current assets "
        "Customer contract liabilities(a) "
        "Other current liabilities(b)"
    ),
    "420 2,158 472 — 94 — 714 264 7,899",
    "428 347 2,126 2,042 594 631 1 — 62 205 16 — 559 467 319 252 7,112 6,188",
]


def _employees_aliases() -> list[str]:
    _, aliases = metric_aliases("employees")
    return aliases


def test_flattened_liability_row_yields_no_employee_candidate():
    candidates = candidates_from_table(
        ["(€ million)", "2022", "2021 2020"],
        [_FLATTENED_LIABILITY_ROW],
        aliases=_employees_aliases(),
        periods=[2022],
        metric="employees",
    )
    assert candidates == []


@pytest.mark.parametrize(
    ("value", "unit", "plausible"),
    [
        (420, "million", False),
        (420, None, False),
        (999, None, False),
        (2_000_001, None, False),
        (89_824, None, True),
        (91_573, None, True),
        (91.6, "thousand", True),
    ],
)
def test_employee_headcount_plausibility_bounds(value, unit, plausible):
    assert plausible_value("employees", value, unit) is plausible


@pytest.mark.integration
def test_record_financial_fact_rejects_implausible_headcount(db_session, users):
    user = users[UserRole.ADMINISTRATOR]
    document = Document(
        title="Sanofi Annual Report on Form 20-F 2022",
        company="Sanofi",
        ticker="SAN",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2022,
        source_url="https://example.com/sanofi-2022.pdf",
        file_path="/tmp/sanofi-2022.pdf",
        file_hash="employee-plausibility-2022",
        status=DocumentStatus.READY,
        uploaded_by=user.id,
        allowed_roles=[UserRole.EQUITY_ANALYST.value],
    )
    db_session.add(document)
    db_session.commit()

    service = ToolRunner(db_session, user, get_settings())
    rejected = service.save_fact(
        company="Sanofi",
        metric="employees",
        period=2022,
        value=420,
        unit="million",
        currency="EUR",
        document_id=document.id,
        page_number=261,
        quote="Employee-related liabilities | 2022 | 420",
    )
    assert rejected is None

    accepted = service.save_fact(
        company="Sanofi",
        metric="employees",
        period=2022,
        value=91_573,
        unit=None,
        currency=None,
        document_id=document.id,
        page_number=8,
        quote="Total employees | December 31, 2022 | 91,573",
    )
    assert accepted is not None
    db_session.commit()
    stored = db_session.scalars(select(FinancialFact).where(FinancialFact.metric == "employees")).all()
    assert [fact.value for fact in stored] == [91_573]
