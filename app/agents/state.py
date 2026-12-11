from typing import TypedDict

from app.agents.planner import ResearchPlan
from app.schemas.research import (
    Contradiction,
    Fact,
    FactCandidate,
    MetricComparison,
    ResearchAnswer,
)


class ResearchState(TypedDict, total=False):
    question: str
    plan: ResearchPlan
    route: str
    facts: list[Fact]
    comparisons: list[MetricComparison]
    contradictions: list[Contradiction]
    missing: list[str]
    candidates: dict[str, list[FactCandidate]]
    answer: ResearchAnswer | None
    refusal: bool
    agents_run: list[str]
    warnings: list[str]
