"""Regression tests from the independent review of ``3e900a8``.

Pinned here:

* ``format_value`` still leaked scientific notation for fractional large values
  (``3_822_627.5``) and for tiny values (``1e-07``);
* the dense branch must embed the stopword-stripped, fiscal-year-normalized
  term list: embedding the raw question dropped recall@5 from 0.7941 to 0.5392
  because "FY2024" is not a lexeme the embedding model knows;
* the lexical OR fallback multiplied its candidate pool twice and computed term
  coverage twice, calling ``to_tsvector``/``to_tsquery`` per term per row;
* only the CLI cleared the derived ``financial_facts`` cache, so an evaluation
  started through the API/service path inherited stale facts.
"""

import uuid

import pytest
from sqlalchemy import select

from app.agents.llm import NullLLM
from app.core.config import get_settings
from app.db.models import (
    Chunk,
    Document,
    DocumentStatus,
    DocumentType,
    FinancialFact,
    UserRole,
)
from app.retrieval import service as retrieval_service
from app.retrieval.service import _lexical_rows, hybrid_search
from app.schemas.research import SearchDocumentsInput
from app.services.evaluation_service import create_run
from app.tools.financial import format_value

# ---------------------------------------------------------------------------
# 1. format_value must never render as scientific notation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (3_822_627.5, "3,822,627.5"),
        (-3_822_627.5, "-3,822,627.5"),
        (3822627, "3,822,627"),
        (1e-07, "0.0000001"),
        (-1e-07, "-0.0000001"),
        (1.5, "1.5"),
        (0.0, "0"),
        (-42.0, "-42"),
    ],
)
def test_format_value_never_uses_scientific_notation(value, expected):
    assert format_value(value) == expected


# ---------------------------------------------------------------------------
# 2. The dense branch embeds the normalized significant terms
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_dense_branch_embeds_normalized_terms(db_session, users, monkeypatch):
    seen: list[str] = []
    inner = retrieval_service.get_embedder()

    class _RecordingEmbedder:
        def embed_query(self, text: str) -> list[float]:
            seen.append(text)
            return inner.embed_query(text)

    monkeypatch.setattr(retrieval_service, "get_embedder", lambda settings=None: _RecordingEmbedder())

    query = "What were Sanofi's net sales in FY2024?"
    hybrid_search(db_session, users[UserRole.EQUITY_ANALYST], query)

    assert seen == ["sanofi net sales 2024"], (
        "the dense branch must embed the normalized terms, not the raw question"
    )


# ---------------------------------------------------------------------------
# 3. Lexical branch cost: capped terms, single coverage pass
# ---------------------------------------------------------------------------


def test_lexical_terms_are_capped_for_query_cost():
    query = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron"
    terms = retrieval_service._lexical_terms(query)
    assert terms == ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
                     "iota", "kappa"]
    assert len(terms) == retrieval_service.MAX_LEXICAL_TERMS == 10


@pytest.mark.integration
def test_lexical_coverage_is_computed_once(db_session, users, monkeypatch):
    user = users[UserRole.EQUITY_ANALYST]
    document = _document(db_session)
    _chunk(db_session, document, 0, "Net sales in 2024 were 48,200 million euros.")
    _chunk(db_session, document, 1, "Net sales grew, with 2024 margins improving.")
    db_session.commit()

    calls: list[int] = []
    real_coverage = retrieval_service._coverage

    def counting_coverage(db, chunk_ids, terms):
        calls.append(len(list(chunk_ids)))
        return real_coverage(db, chunk_ids, terms)

    monkeypatch.setattr(retrieval_service, "_coverage", counting_coverage)

    rows = _lexical_rows(db_session, user, "What were net sales in 2024?", _filters(), 2)
    assert rows, "the fixture query must match the inserted chunks"
    assert len(calls) == 1, "coverage must be computed once over the merged candidate set"


# ---------------------------------------------------------------------------
# 4. The evaluation service clears derived facts; research queries do not
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_create_run_clears_stale_derived_facts(db_session, users):
    document = _document(db_session)
    _fact(db_session, document, value=18.8, verified=False)
    db_session.commit()
    assert db_session.scalars(select(FinancialFact)).all()

    create_run(db_session, "abc123", get_settings(), NullLLM())

    assert db_session.scalars(select(FinancialFact)).all() == []


@pytest.mark.integration
def test_create_run_keep_facts_preserves_derived_facts(db_session, users):
    document = _document(db_session)
    _fact(db_session, document, value=5400, verified=True)
    db_session.commit()

    create_run(db_session, "abc123", get_settings(), NullLLM(), keep_facts=True)

    assert len(db_session.scalars(select(FinancialFact)).all()) == 1


@pytest.mark.integration
def test_research_query_does_not_clear_derived_facts(db_session, users):
    document = _document(db_session)
    fact = _fact(db_session, document, value=5400, verified=True)
    db_session.commit()

    retrieval_service.search_documents(
        db_session,
        users[UserRole.EQUITY_ANALYST],
        SearchDocumentsInput(query="net income 2024", filters=_filters()),
    )

    assert db_session.get(FinancialFact, fact.id) is not None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _filters():
    from app.schemas.research import SearchFilters

    return SearchFilters(company="Sanofi")


def _document(session, year: int = 2024) -> Document:
    suffix = uuid.uuid4().hex
    document = Document(
        title=f"Sanofi Annual Report {year}",
        company="Sanofi",
        ticker="SAN",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=year,
        source_url=f"https://example.com/{suffix}.pdf",
        file_path=f"/tmp/{suffix}.pdf",
        file_hash=suffix,
        status=DocumentStatus.READY,
        allowed_roles=UserRole.all_values(),
    )
    session.add(document)
    session.flush()
    return document


def _chunk(session, document: Document, index: int, content: str) -> Chunk:
    chunk = Chunk(
        document_id=document.id,
        page_number=index + 1,
        chunk_index=index,
        kind="text",
        content=content,
    )
    session.add(chunk)
    session.flush()
    return chunk


def _fact(
    session,
    document: Document,
    *,
    value: float,
    verified: bool,
    period: int = 2024,
) -> FinancialFact:
    fact = FinancialFact(
        company=document.company,
        metric="net_income",
        metric_label="Net income",
        period=period,
        value=value,
        unit="million",
        currency="EUR",
        document_id=document.id,
        page_number=10,
        quote=f"Net income {value}",
        source_kind="table",
        verified=verified,
    )
    session.add(fact)
    session.flush()
    return fact
