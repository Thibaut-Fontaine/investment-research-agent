"""Contract tests for the typed ``lightrag_query`` tool.

The tool depends only on the ``GraphRetriever`` protocol, so these tests inject
a fake backend and never import ``lightrag`` or call an LLM.
"""

from uuid import uuid4

import pytest

from app.core.config import Settings
from app.db.models import Document, DocumentStatus, DocumentType, UserRole
from app.schemas.research import (
    GraphContext,
    GraphEntity,
    GraphQueryResult,
    GraphRelation,
    GraphSource,
    LightRAGQueryInput,
)
from app.tools.service import ToolRunner, tool_schemas

pytestmark = pytest.mark.integration


def _document(session, *, title, company, allowed_roles, fiscal_year=2024, doc_type=None):
    document = Document(
        title=title,
        company=company,
        doc_type=doc_type or DocumentType.ANNUAL_REPORT,
        fiscal_year=fiscal_year,
        file_path=f"data/{uuid4().hex}.pdf",
        file_hash=uuid4().hex,
        page_count=1,
        status=DocumentStatus.READY,
        allowed_roles=allowed_roles,
    )
    session.add(document)
    session.commit()
    return document


def _source(document, page=42):
    return GraphSource(
        chunk_id=uuid4(),
        document_id=document.id,
        page_number=page,
        document_title=document.title,
        company=document.company,
        fiscal_year=document.fiscal_year,
        doc_type=document.doc_type,
        excerpt=f"{document.company} excerpt from page {page}.",
        file_path=f"{document.company.lower()}/2024/p042_c03.txt",
    )


class FakeGraphRetriever:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls: list[tuple[str, int, str]] = []

    def query(self, query, limit=5, mode="hybrid"):
        self.calls.append((query, limit, mode))
        if self.error is not None:
            raise self.error
        payload = self.result.model_copy(deep=True)
        payload.query = query
        payload.mode = mode
        return payload


def _result(*sources):
    return GraphQueryResult(
        query="Sanofi net sales",
        mode="hybrid",
        context="Entities:\n- Sanofi (organization): healthcare company",
        entities=[GraphEntity(name="Sanofi", entity_type="organization", description="Healthcare")],
        relations=[GraphRelation(source="Sanofi", target="Regeneron", description="Partner")],
        sources=list(sources),
    )


def test_lightrag_query_is_registered_with_typed_schema():
    schemas = tool_schemas()
    assert "lightrag_query" in schemas
    input_schema = schemas["lightrag_query"]["input_schema"]
    assert {"query", "limit", "mode", "filters"} <= set(input_schema["properties"])
    assert LightRAGQueryInput(query="Sanofi revenue").limit == 5
    assert LightRAGQueryInput(query="Sanofi revenue").mode == "hybrid"
    with pytest.raises(ValueError):
        LightRAGQueryInput(query="x")


def test_tool_returns_graph_context_from_injected_backend(db_session, users):
    visible = _document(
        db_session,
        title="Sanofi URD 2024",
        company="Sanofi",
        allowed_roles=["equity_analyst", "esg_analyst", "credit_analyst"],
    )
    backend = FakeGraphRetriever(_result(_source(visible)))
    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST], graph=backend)

    output = runner.lightrag_query(LightRAGQueryInput(query="Sanofi net sales", limit=4))

    assert isinstance(output, GraphContext)
    assert output.degraded is False
    assert output.mode == "hybrid"
    assert len(output.sources) == 1
    assert output.sources[0].document_id == visible.id
    assert output.sources[0].page_number == 42
    kinds = {item.kind for item in output.items}
    assert {"entity", "relation", "passage"} <= kinds
    assert output.context.startswith("Entities:")
    assert backend.calls == [("Sanofi net sales", 4, "hybrid")]
    trace = [t for t in runner.traces if t.tool == "lightrag_query"]
    assert len(trace) == 1 and trace[0].success is True


def test_tool_drops_sources_the_user_cannot_access(db_session, users):
    public = _document(
        db_session,
        title="Sanofi URD 2024",
        company="Sanofi",
        allowed_roles=["equity_analyst", "esg_analyst", "credit_analyst"],
    )
    restricted = _document(
        db_session,
        title="BNP Paribas URD 2024",
        company="BNP Paribas",
        allowed_roles=["credit_analyst"],
    )
    backend = FakeGraphRetriever(_result(_source(public), _source(restricted, page=7)))

    equity = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST], graph=backend)
    equity_output = equity.lightrag_query(LightRAGQueryInput(query="group net sales"))

    assert [source.document_id for source in equity_output.sources] == [public.id]
    assert equity_output.context == ""
    assert "withheld" in (equity_output.note or "")
    # Graph text cannot be attributed after the fact, so it is withheld
    # entirely when any source was restricted.
    assert {item.kind for item in equity_output.items} == {"passage"}

    credit = ToolRunner(db_session, users[UserRole.CREDIT_ANALYST], graph=backend)
    credit_output = credit.lightrag_query(LightRAGQueryInput(query="group net sales"))
    assert {source.document_id for source in credit_output.sources} == {
        public.id,
        restricted.id,
    }
    assert credit_output.context.startswith("Entities:")


def test_tool_applies_metadata_filters(db_session, users):
    recent = _document(
        db_session,
        title="Sanofi URD 2024",
        company="Sanofi",
        allowed_roles=["equity_analyst", "esg_analyst", "credit_analyst"],
        fiscal_year=2024,
    )
    older = _document(
        db_session,
        title="Sanofi URD 2023",
        company="Sanofi",
        allowed_roles=["equity_analyst", "esg_analyst", "credit_analyst"],
        fiscal_year=2023,
    )
    backend = FakeGraphRetriever(_result(_source(recent), _source(older, page=3)))
    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST], graph=backend)

    output = runner.lightrag_query(
        LightRAGQueryInput(query="Sanofi net sales", filters={"fiscal_years": [2023]})
    )

    assert [source.fiscal_year for source in output.sources] == [2023]


def test_tool_degrades_when_lightrag_is_disabled(db_session, users):
    runner = ToolRunner(
        db_session,
        users[UserRole.EQUITY_ANALYST],
        settings=Settings(lightrag_enabled=False),
    )

    output = runner.lightrag_query(LightRAGQueryInput(query="Sanofi net sales"))

    assert isinstance(output, GraphContext)
    assert output.degraded is True
    assert output.sources == []
    assert "disabled" in (output.note or "").lower()
    assert any(t.tool == "lightrag_query" for t in runner.traces)


def test_tool_degrades_instead_of_raising_when_backend_fails(db_session, users):
    backend = FakeGraphRetriever(error=RuntimeError("index corrupt"))
    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST], graph=backend)

    output = runner.lightrag_query(LightRAGQueryInput(query="Sanofi net sales"))

    assert output.degraded is True
    assert "index corrupt" in (output.note or "")
    assert output.duration_ms >= 0
