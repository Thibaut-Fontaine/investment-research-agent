"""LangGraph routing and citation tests for the optional LightRAG layer.

No test imports ``lightrag`` or calls an LLM: the graph tool is exercised
through an injected ``GraphRetriever`` (or a stub tool) that returns a canned
``GraphContext``, so the routing, RBAC and citation contracts are checked
offline.
"""

from uuid import uuid4

import pytest

from app.agents.context import ResearchContext
from app.agents.graph import run_graph
from app.agents.llm import NullLLM
from app.agents.nodes import _comparable_pair, graph_research_node, select_route
from app.agents.planner import CorpusContext, ResearchPlan
from app.core.config import Settings
from app.db.models import Chunk, Document, DocumentStatus, DocumentType, UserRole
from app.schemas.research import (
    EvidenceItem,
    GraphContext,
    GraphQueryResult,
    GraphSource,
    LightRAGQueryInput,
    PeriodValue,
    SearchDocumentsOutput,
    ToolCallTrace,
)
from app.tools.service import ToolRunner

PUBLIC_ROLES = ["equity_analyst", "esg_analyst", "credit_analyst"]
QUESTION = "What is Sanofi's research pipeline strategy?"
OTHER_QUESTION = "What is Sanofi's distribution agreement strategy?"


# ---------------------------------------------------------------------------
# Conditional routing (pure)
# ---------------------------------------------------------------------------


def _plan(**overrides) -> ResearchPlan:
    base = dict(intent="qualitative", company="Sanofi", search_query=QUESTION)
    base.update(overrides)
    return ResearchPlan(**base)  # type: ignore[arg-type]


def test_route_selects_graph_only_when_enabled_and_eligible():
    qualitative = _plan()
    assert select_route(qualitative, has_evidence=True, lightrag_enabled=True) == "graph"
    assert select_route(_plan(intent="esg"), has_evidence=True, lightrag_enabled=True) == "graph"


def test_route_falls_back_to_verify_when_lightrag_is_disabled():
    assert select_route(_plan(), has_evidence=True, lightrag_enabled=False) == "verify"


def test_route_never_sends_financial_or_contradiction_questions_to_the_graph():
    financial = _plan(
        intent="financial_comparison", metrics=["revenue"], periods=[2023, 2024], needs_financial=True
    )
    assert select_route(financial, has_evidence=True, lightrag_enabled=True) == "financial"
    contradiction = _plan(intent="contradiction")
    assert select_route(contradiction, has_evidence=True, lightrag_enabled=True) == "verify"


def test_route_keeps_report_and_financial_precedence():
    assert select_route(_plan(out_of_scope=True), has_evidence=True, lightrag_enabled=True) == "report"
    assert select_route(_plan(), has_evidence=False, lightrag_enabled=True) == "report"
    # needs_financial wins over the graph even for an ESG question with figures.
    esg_financial = _plan(
        intent="esg",
        metrics=["scope1_2_emissions"],
        periods=[2024],
        needs_financial=True,
    )
    assert select_route(esg_financial, has_evidence=True, lightrag_enabled=True) == "financial"


# ---------------------------------------------------------------------------
# Fixtures shared by the workflow tests
# ---------------------------------------------------------------------------


def _document_with_chunk(
    session,
    *,
    company="Sanofi",
    allowed_roles=None,
    content,
    page=12,
    title="Sanofi URD 2024",
    chunk_index=0,
):
    document = Document(
        title=title,
        company=company,
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        file_path=f"data/{uuid4().hex}.pdf",
        file_hash=uuid4().hex,
        page_count=max(page, 1),
        status=DocumentStatus.READY,
        allowed_roles=list(allowed_roles or PUBLIC_ROLES),
    )
    session.add(document)
    session.commit()
    chunk = Chunk(
        document_id=document.id,
        page_number=page,
        chunk_index=chunk_index,
        kind="text",
        content=content,
        token_count=len(content) // 4,
        metadata_json={},
    )
    session.add(chunk)
    session.commit()
    return document, chunk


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


class StubTool:
    """Minimal tool surface: canned retrieval, canned graph answer."""

    def __init__(self, evidence=None, graph_context=None):
        self.evidence = list(evidence or [])
        self.graph_context = graph_context
        self.traces: list[ToolCallTrace] = []
        self.graph_calls: list[LightRAGQueryInput] = []

    def search_documents(self, payload):
        self.traces.append(ToolCallTrace(tool="search_documents", success=True, latency_ms=0.0))
        return SearchDocumentsOutput(
            query=payload.query,
            results=list(self.evidence),
            candidate_count=len(self.evidence),
            duration_ms=0.0,
        )

    def lightrag_query(self, payload):
        self.graph_calls.append(payload)
        self.traces.append(ToolCallTrace(tool="lightrag_query", success=True, latency_ms=0.0))
        assert self.graph_context is not None
        return self.graph_context


def _evidence(page=12) -> EvidenceItem:
    return EvidenceItem(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Sanofi URD 2024",
        company="Sanofi",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        page_number=page,
        excerpt="Sanofi's research pipeline strategy focuses on immunology and vaccines.",
    )


def _context(db, user, tool, *, enabled=True) -> ResearchContext:
    return ResearchContext(
        db=db,
        user=user,
        settings=Settings(lightrag_enabled=enabled),
        llm=NullLLM(),
        corpus=CorpusContext(companies={"Sanofi": [2024]}, doc_types=["annual_report"]),
        tool=tool,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# End-to-end route: graph evidence becomes a normal page-level citation
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_graph_route_merges_page_cited_evidence_and_traces_the_tool(db_session, users):
    user = users[UserRole.EQUITY_ANALYST]
    document, matching = _document_with_chunk(
        db_session,
        content="Sanofi's research pipeline strategy focuses on immunology and vaccines.",
        page=12,
        chunk_index=0,
    )
    graph_document, graph_only = _document_with_chunk(
        db_session,
        content="The group signed a supply agreement for a rare-disease treatment.",
        page=77,
        chunk_index=1,
        title=document.title,
    )
    source = GraphSource(
        chunk_id=graph_only.id,
        document_id=graph_document.id,
        page_number=77,
        document_title=graph_document.title,
        company="Sanofi",
        fiscal_year=2024,
        doc_type=DocumentType.ANNUAL_REPORT,
        excerpt="The group signed a supply agreement for a rare-disease treatment.",
        file_path="sanofi/2024/p0077_c01.txt",
    )
    backend = FakeGraphRetriever(GraphQueryResult(query=QUESTION, mode="hybrid", sources=[source]))
    ctx = _context(
        db_session, user, ToolRunner(db_session, user, settings=Settings(lightrag_enabled=True), graph=backend)
    )

    state = run_graph(ctx, QUESTION)
    answer = state["answer"]

    assert answer is not None
    assert "graph" in answer.routing.agents_run
    assert "graph_agent=True" in answer.routing.route_explanation
    assert "graph_evidence=1" in answer.routing.route_explanation
    graph_traces = [t for t in answer.routing.tool_calls if t.tool == "lightrag_query"]
    assert graph_traces and graph_traces[0].success is True
    assert len(backend.calls) == 1
    # The graph-only chunk is now normal evidence with its real page.
    assert graph_only.id in {item.chunk_id for item in ctx.evidence}
    citation_pages = {(c.document_id, c.page_number) for c in answer.citations}
    assert (graph_document.id, 77) in citation_pages


@pytest.mark.integration
def test_graph_route_is_skipped_when_lightrag_is_disabled(db_session, users):
    user = users[UserRole.EQUITY_ANALYST]
    tool = StubTool(
        evidence=[_evidence()],
        graph_context=GraphContext(
            query=QUESTION,
            mode="hybrid",
            sources=[
                GraphSource(
                    chunk_id=uuid4(),
                    document_id=uuid4(),
                    page_number=5,
                    document_title="Sanofi URD 2024",
                    company="Sanofi",
                    fiscal_year=2024,
                    doc_type=DocumentType.ANNUAL_REPORT,
                )
            ],
        ),
    )
    ctx = _context(db_session, user, tool, enabled=False)

    state = run_graph(ctx, QUESTION)
    answer = state["answer"]

    assert state["route"] == "verify"
    assert "graph" not in answer.routing.agents_run
    assert tool.graph_calls == []
    assert all(t.tool != "lightrag_query" for t in answer.routing.tool_calls)


# ---------------------------------------------------------------------------
# Degraded / empty graph output is never fatal
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_degraded_graph_output_is_non_fatal_and_explained(db_session, users):
    user = users[UserRole.EQUITY_ANALYST]
    tool = StubTool(
        evidence=[_evidence()],
        graph_context=GraphContext(
            query=QUESTION,
            mode="hybrid",
            degraded=True,
            note="LightRAG index not found; run scripts/index_lightrag.py.",
        ),
    )
    ctx = _context(db_session, user, tool)

    state = run_graph(ctx, QUESTION)
    answer = state["answer"]

    assert answer is not None
    assert "graph" in answer.routing.agents_run
    assert any("knowledge-graph" in note.lower() for note in answer.missing_evidence)
    # The standard retrieval evidence is still there and still citable.
    assert ctx.evidence
    assert any("retrieval" in note.lower() for note in answer.missing_evidence)


@pytest.mark.integration
def test_empty_graph_output_falls_back_to_standard_evidence(db_session, users):
    user = users[UserRole.EQUITY_ANALYST]
    tool = StubTool(
        evidence=[_evidence()],
        graph_context=GraphContext(query=QUESTION, mode="hybrid"),
    )
    ctx = _context(db_session, user, tool)
    before = len(ctx.evidence)

    state = run_graph(ctx, QUESTION)
    answer = state["answer"]

    assert len(ctx.evidence) >= before
    assert any("no usable citations" in note.lower() for note in answer.missing_evidence)
    assert tool.graph_calls and isinstance(tool.graph_calls[0], LightRAGQueryInput)


@pytest.mark.integration
def test_graph_tool_exception_does_not_break_the_request(db_session, users):
    user = users[UserRole.EQUITY_ANALYST]
    tool = StubTool(evidence=[_evidence()])

    def boom(payload):
        tool.traces.append(
            ToolCallTrace(tool="lightrag_query", success=False, latency_ms=0.0, error="boom")
        )
        raise RuntimeError("adapter exploded")

    tool.lightrag_query = boom  # type: ignore[method-assign]
    ctx = _context(db_session, user, tool)

    state = run_graph(ctx, QUESTION)
    answer = state["answer"]

    assert answer is not None
    assert any("knowledge-graph" in note.lower() for note in answer.missing_evidence)


# ---------------------------------------------------------------------------
# RBAC: the node re-checks access even if the adapter leaks a source
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_graph_node_drops_a_source_the_user_cannot_read(db_session, users):
    user = users[UserRole.EQUITY_ANALYST]
    restricted_doc, restricted_chunk = _document_with_chunk(
        db_session,
        company="BNP Paribas",
        allowed_roles=["credit_analyst"],
        content="Restricted credit-only covenant schedule.",
        page=9,
    )
    leaked = GraphSource(
        chunk_id=restricted_chunk.id,
        document_id=restricted_doc.id,
        page_number=9,
        document_title=restricted_doc.title,
        company="BNP Paribas",
        fiscal_year=2024,
        doc_type=DocumentType.ANNUAL_REPORT,
        excerpt="Restricted credit-only covenant schedule.",
        file_path="bnp/2024/p0009_c00.txt",
    )
    tool = StubTool(
        evidence=[_evidence()],
        graph_context=GraphContext(query=QUESTION, mode="hybrid", sources=[leaked]),
    )
    ctx = _context(db_session, user, tool)

    result = graph_research_node(
        {"question": OTHER_QUESTION, "plan": _plan(), "agents_run": [], "missing": []},
        ctx,
    )

    assert restricted_chunk.id not in {item.chunk_id for item in ctx.evidence}
    assert ctx.graph_evidence_ids == set()
    assert result["route"] == "verify"
    assert any("role" in note.lower() for note in result["missing"])


@pytest.mark.integration
def test_graph_node_does_not_duplicate_standard_evidence(db_session, users):
    user = users[UserRole.EQUITY_ANALYST]
    document, chunk = _document_with_chunk(
        db_session,
        content="Sanofi's research pipeline strategy focuses on immunology and vaccines.",
        page=12,
    )
    existing = EvidenceItem(
        chunk_id=chunk.id,
        document_id=document.id,
        document_title=document.title,
        company="Sanofi",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        page_number=12,
        excerpt=chunk.content,
    )
    source = GraphSource(
        chunk_id=chunk.id,
        document_id=document.id,
        page_number=12,
        document_title=document.title,
        company="Sanofi",
        fiscal_year=2024,
        doc_type=DocumentType.ANNUAL_REPORT,
        excerpt=chunk.content,
    )
    tool = StubTool(
        evidence=[existing],
        graph_context=GraphContext(query=QUESTION, mode="hybrid", sources=[source]),
    )
    ctx = _context(db_session, user, tool)
    ctx.add_evidence(existing)

    result = graph_research_node(
        {"question": QUESTION, "plan": _plan(), "agents_run": [], "missing": []},
        ctx,
    )

    assert len(ctx.evidence) == 1
    assert ctx.graph_evidence_ids == set()
    assert any("already" in note.lower() for note in result["missing"])


# ---------------------------------------------------------------------------
# Period variance: a unitless value must be read in the other side's scale
# ---------------------------------------------------------------------------


def test_comparable_pair_scales_a_unitless_value_to_the_given_unit():
    previous = PeriodValue(period=2023, value=41635.0, unit=None, currency="EUR")
    current = PeriodValue(period=2024, value=41.6, unit="billion", currency="EUR")

    pair = _comparable_pair(previous, current)

    assert pair is not None
    prev_value, cur_value, unit = pair
    assert unit == "million"
    # The unitless figure is read at face value (millions); the billion side is
    # converted to millions.
    assert prev_value == pytest.approx(41_635.0)
    assert cur_value == pytest.approx(41_600.0)
    assert abs(cur_value - prev_value) / abs(prev_value) < 0.01


def test_comparable_pair_scales_a_unitless_current_value():
    previous = PeriodValue(period=2023, value=41.6, unit="billion", currency="EUR")
    current = PeriodValue(period=2024, value=41635.0, unit=None, currency="EUR")

    pair = _comparable_pair(previous, current)

    assert pair is not None
    prev_value, cur_value, unit = pair
    assert unit == "million"
    assert prev_value == pytest.approx(41_600.0)
    assert cur_value == pytest.approx(41_635.0)


def test_comparable_pair_still_rejects_incompatible_units():
    percent = PeriodValue(period=2024, value=12.5, unit="percent")
    assert _comparable_pair(PeriodValue(period=2023, value=41635.0), percent) is None
    assert (
        _comparable_pair(
            PeriodValue(period=2023, value=1.0, unit="million", currency="EUR"),
            PeriodValue(period=2024, value=1.0, unit="million", currency="USD"),
        )
        is None
    )
