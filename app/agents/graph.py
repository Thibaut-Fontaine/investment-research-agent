from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.context import ResearchContext
from app.agents.nodes import (
    financial_node,
    graph_research_node,
    report_node,
    research_node,
    verify_node,
)
from app.agents.state import ResearchState


def build_research_graph(ctx: ResearchContext):
    graph = StateGraph(ResearchState)
    graph.add_node("research", lambda state: research_node(state, ctx))
    graph.add_node("graph_research", lambda state: graph_research_node(state, ctx))
    graph.add_node("financial", lambda state: financial_node(state, ctx))
    graph.add_node("verify", lambda state: verify_node(state, ctx))
    graph.add_node("report", lambda state: report_node(state, ctx))

    graph.add_edge(START, "research")
    graph.add_conditional_edges(
        "research",
        _route_after_research,
        {
            "financial": "financial",
            "graph": "graph_research",
            "verify": "verify",
            "report": "report",
        },
    )
    graph.add_edge("graph_research", "verify")
    graph.add_edge("financial", "verify")
    graph.add_edge("verify", "report")
    graph.add_edge("report", END)
    return graph.compile()


def _route_after_research(state: ResearchState) -> str:
    route = state.get("route", "verify")
    if route not in {"financial", "verify", "report", "graph"}:
        return "verify"
    return route


def run_graph(ctx: ResearchContext, question: str) -> dict[str, Any]:
    compiled = build_research_graph(ctx)
    initial: ResearchState = {
        "question": question,
        "agents_run": [],
        "facts": [],
        "comparisons": [],
        "contradictions": [],
        "missing": [],
        "candidates": {},
        "warnings": [],
    }
    return compiled.invoke(initial, config={"recursion_limit": 12})
