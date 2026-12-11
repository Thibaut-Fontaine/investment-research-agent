"""Integration tests: table citations must quote stored source text and LLM
headlines must be grounded in cited evidence."""

from uuid import uuid4

import pytest
from sqlalchemy import select

from app.agents.llm import LLMResult
from app.db.models import Chunk, Document, DocumentStatus, DocumentType, TableRecord, UserRole
from app.services.research_service import ask_question

pytestmark = pytest.mark.integration


def _add_source(
    db_session,
    user,
    *,
    title: str,
    doc_type: DocumentType,
    fiscal_year: int,
    page: int,
    prose: str,
    markdown: str,
    columns: list,
    rows: list,
) -> Document:
    document = Document(
        title=title,
        company="Sanofi",
        ticker="SAN",
        doc_type=doc_type,
        fiscal_year=fiscal_year,
        file_path=f"/tmp/{uuid4().hex}.pdf",
        file_hash=uuid4().hex,
        page_count=page,
        status=DocumentStatus.READY,
        allowed_roles=UserRole.all_values(),
        uploaded_by=user.id,
    )
    db_session.add(document)
    db_session.flush()
    chunk = Chunk(
        document_id=document.id,
        page_number=page,
        chunk_index=0,
        kind="text",
        content=prose,
        token_count=len(prose.split()),
    )
    db_session.add(chunk)
    db_session.flush()
    db_session.add(
        TableRecord(
            document_id=document.id,
            page_number=page,
            table_index=0,
            caption=markdown.splitlines()[0],
            markdown=markdown,
            columns_json=columns,
            rows_json=rows,
            chunk_id=chunk.id,
        )
    )
    db_session.commit()
    return document


@pytest.fixture
def sanofi_sources(db_session, users) -> dict[str, Document]:
    """Sanofi annual/ESG sources whose table records hold the real figures.

    The prose chunks deliberately omit the numeric values so a citation can
    only be grounded by the stored TableRecord markdown.
    """
    admin = users[UserRole.ADMINISTRATOR]
    documents: dict[str, Document] = {}
    documents["ar2023"] = _add_source(
        db_session,
        admin,
        title="Sanofi Annual Report on Form 20-F 2023",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2023,
        page=67,
        prose=(
            "Sanofi consolidated net sales and revenue for fiscal year 2023 "
            "(FY2023), fiscal year 2022 (FY2022) and fiscal year 2024 (FY2024) "
            "are presented in the consolidated net sales table below."
        ),
        markdown=(
            "| EUR million | 2023 | 2022 |\n"
            "|---|---|---|\n"
            "| Net sales | 43,070 | 42,997 |"
        ),
        columns=["EUR million", "2023", "2022"],
        rows=[["Net sales", "43,070", "42,997"]],
    )
    documents["ar2024"] = _add_source(
        db_session,
        admin,
        title="Sanofi Annual Report on Form 20-F 2024",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        page=71,
        prose=(
            "Sanofi consolidated net sales and revenue for fiscal year 2023 "
            "(FY2023), fiscal year 2022 (FY2022) and fiscal year 2024 (FY2024) "
            "are presented in the consolidated net sales table below."
        ),
        markdown=(
            "| EUR million | 2024 | 2023 |\n"
            "|---|---|---|\n"
            "| Net sales | 41,081 | 43,070 |"
        ),
        columns=["EUR million", "2024", "2023"],
        rows=[["Net sales", "41,081", "43,070"]],
    )
    documents["esg2023"] = _add_source(
        db_session,
        admin,
        title="Sanofi Sustainability Statement 2023",
        doc_type=DocumentType.ESG_REPORT,
        fiscal_year=2023,
        page=38,
        prose=(
            "Sanofi total Scope 1 and 2 market-based emissions for fiscal year 2022 "
            "(FY2022), fiscal year 2023 (FY2023) and fiscal year 2024 (FY2024) "
            "are presented in the emissions table below."
        ),
        markdown=(
            "| tCO2e | 2022 | 2023 |\n"
            "|---|---|---|\n"
            "| Total Scope 1 & 2 (market-based) | 450,361 | 423,222 |"
        ),
        columns=["tCO2e", "2022", "2023"],
        rows=[["Total Scope 1 & 2 (market-based) (tCO2e)", "450,361", "423,222"]],
    )
    documents["esg2024"] = _add_source(
        db_session,
        admin,
        title="Sanofi Sustainability Statement 2024",
        doc_type=DocumentType.ESG_REPORT,
        fiscal_year=2024,
        page=42,
        prose=(
            "Sanofi total Scope 1 and 2 market-based emissions for fiscal year 2022 "
            "(FY2022), fiscal year 2023 (FY2023) and fiscal year 2024 (FY2024) "
            "are presented in the emissions table below."
        ),
        markdown=(
            "| tCO2e | 2023 | 2024 |\n"
            "|---|---|---|\n"
            "| Total Scope 1 & 2 (market-based) | 423,222 | 374,349 |"
        ),
        columns=["tCO2e", "2023", "2024"],
        rows=[["Total Scope 1 & 2 (market-based) (tCO2e)", "423,222", "374,349"]],
    )
    return documents


def _stored_texts(db_session, document_id) -> list[str]:  # type: ignore[no-untyped-def]
    tables = db_session.scalars(
        select(TableRecord).where(TableRecord.document_id == document_id)
    ).all()
    chunks = db_session.scalars(
        select(Chunk).where(Chunk.document_id == document_id)
    ).all()
    return [t.markdown for t in tables] + [c.content for c in chunks]


def _assert_citations_are_verbatim(db_session, answer) -> None:  # type: ignore[no-untyped-def]
    assert answer["citations"]
    for citation in answer["citations"]:
        sources = _stored_texts(db_session, citation["document_id"])
        assert any(citation["excerpt"] in source for source in sources), citation["excerpt"]


def _cited_excerpts(answer) -> str:  # type: ignore[no-untyped-def]
    return "\n".join(citation["excerpt"] for citation in answer["citations"])


def test_net_sales_comparison_uses_stored_table_text(db_session, users, sanofi_sources):
    query = ask_question(
        db_session,
        users[UserRole.EQUITY_ANALYST],
        "Compare Sanofi's net sales across FY2022, FY2023 and FY2024.",
    )
    answer = query.answer
    assert answer is not None
    assert answer["refusal"] is False
    revenue = next(c for c in answer["comparisons"] if c["metric"] == "revenue")
    assert [p["value"] for p in revenue["periods"]] == [42997, 43070, 41081]

    _assert_citations_are_verbatim(db_session, answer)
    excerpts = _cited_excerpts(answer)
    for value in ("42,997", "43,070", "41,081"):
        assert value in excerpts


def test_scope_emissions_comparison_uses_stored_table_text(
    db_session, users, sanofi_sources
):
    query = ask_question(
        db_session,
        users[UserRole.EQUITY_ANALYST],
        "Compare Sanofi's total Scope 1 and 2 market-based emissions across "
        "FY2022, FY2023 and FY2024.",
    )
    answer = query.answer
    assert answer is not None
    assert answer["refusal"] is False
    scope = next(c for c in answer["comparisons"] if c["metric"] == "scope1_2_emissions")
    assert [p["value"] for p in scope["periods"]] == [450361, 423222, 374349]

    _assert_citations_are_verbatim(db_session, answer)
    excerpts = _cited_excerpts(answer)
    for value in ("450,361", "423,222", "374,349"):
        assert value in excerpts


def test_fabricated_table_value_is_not_confirmed(db_session, users):
    admin = users[UserRole.ADMINISTRATOR]
    _add_source(
        db_session,
        admin,
        title="Sanofi Annual Report on Form 20-F 2024",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        page=67,
        prose=(
            "Sanofi consolidated net sales for fiscal year 2024 (FY2024) are "
            "presented in the consolidated net sales table below."
        ),
        markdown=(
            "| EUR million | 2024 |\n|---|---|\n| Net sales | 41,081 |"
        ),
        columns=["EUR million", "2024"],
        # Corrupted layout row: the value is absent from the stored markdown.
        rows=[["Net sales", "99,999"]],
    )
    query = ask_question(
        db_session,
        users[UserRole.EQUITY_ANALYST],
        "What were Sanofi's net sales in FY2024?",
    )
    answer = query.answer
    assert answer is not None
    values = [f["value"] for f in answer["verified_facts"] if f.get("value") is not None]
    values += [p["value"] for c in answer["comparisons"] for p in c["periods"]]
    assert 99999 not in values
    assert all(abs(value - 99999) > 1 for value in values)


class _StubLLM:
    """Configured stub: deterministic plan, canned report payload."""

    configured = True
    model = "stub-llm"

    def __init__(self, report: dict) -> None:
        self.report = report

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 2000,
        temperature: float | None = None,
    ) -> LLMResult:
        data = self.report if "reporting agent" in system else {}
        return LLMResult(data=data, raw_text="{}", model=self.model, latency_ms=0.0)


def test_ungrounded_llm_headline_falls_back_to_deterministic(
    db_session, users, ingested_corpus
):
    question = (
        "Compare Schneider Electric revenue across FY2022, FY2023 and FY2024."
    )
    baseline = ask_question(
        db_session, users[UserRole.EQUITY_ANALYST], question
    ).answer
    stub = _StubLLM(
        {
            "headline": "Revenue reached 99,999 million euros in FY2024",
            "summary": "Figures were retrieved from the annual reports [E1].",
            "claims": [],
            "interpretations": [],
        }
    )
    answer = ask_question(
        db_session, users[UserRole.EQUITY_ANALYST], question, llm=stub
    ).answer
    assert answer is not None
    assert baseline is not None
    assert "99,999" not in answer["headline"]
    assert answer["headline"] == baseline["headline"]
    # The grounded summary is still accepted; only the headline is rejected.
    assert answer["summary"].startswith("Figures were retrieved")
