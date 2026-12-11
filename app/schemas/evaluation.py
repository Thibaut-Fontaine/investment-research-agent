from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class ExpectedSource(BaseModel):
    document_title: str
    page: int | None = None
    company: str | None = None
    fiscal_year: int | None = None


class ExpectedNumber(BaseModel):
    value: float
    tolerance: float = 0.01
    unit: str | None = None


class EvalQuestion(BaseModel):
    id: str
    question: str
    category: Literal[
        "financial_comparison",
        "retrieval",
        "qualitative",
        "contradiction",
        "missing_evidence",
        "permission",
    ]
    company: str | None = None
    periods: list[int] = Field(default_factory=list)
    expected_answer: str = ""
    expected_numbers: list[ExpectedNumber] = Field(default_factory=list)
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    expected_intent: str | None = None
    expected_tools: list[str] = Field(default_factory=list)
    should_refuse: bool = False
    expect_contradiction: bool = False
    user_role: str = "equity_analyst"
    restricted_document_title: str | None = None
    retrieval_query: str | None = None
    filters: dict = Field(default_factory=dict)
    notes: str | None = None


class EvalDataset(BaseModel):
    version: int = 1
    name: str = "investment-research-eval"
    description: str = ""
    questions: list[EvalQuestion]


class QuestionResult(BaseModel):
    question_id: str
    question: str
    category: str
    passed: bool
    metrics: dict[str, float | bool | None] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class EvaluationMetrics(BaseModel):
    total_questions: int
    passed: int
    pass_rate: float
    recall_at_k: float
    precision_at_k: float
    answer_accuracy: float
    faithfulness: float
    citation_correctness: float
    unsupported_claims: float
    routing_accuracy: float
    tool_selection_accuracy: float
    missing_info_handling: float
    contradiction_detection: float
    permission_enforcement: float
    mean_latency_ms: float


class EvaluationReport(BaseModel):
    run_id: UUID
    status: str
    dataset_hash: str
    git_commit: str | None
    model: str | None
    started_at: datetime
    finished_at: datetime | None
    metrics: EvaluationMetrics | None = None
    results: list[QuestionResult] = Field(default_factory=list)
    failure_cases: list[QuestionResult] = Field(default_factory=list)
    report_path: str | None = None


class EvaluationRunRequest(BaseModel):
    dataset_path: str | None = None
    limit: int | None = Field(default=None, ge=1, le=100)
    judge: bool = False


class EvaluationRunSummary(BaseModel):
    id: UUID
    status: str
    dataset_hash: str | None
    model: str | None
    git_commit: str | None
    metrics: dict[str, Any] | None
    report_path: str | None
    started_at: datetime
    finished_at: datetime | None
    error: str | None


class EvaluationRunList(BaseModel):
    items: list[EvaluationRunSummary]
    total: int
