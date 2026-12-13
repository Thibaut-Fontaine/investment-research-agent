from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.db.models import DocumentType


class GraphSource(BaseModel):
    """Page-cited provenance for one knowledge-graph retrieval hit."""

    chunk_id: UUID | None = None
    document_id: UUID
    page_number: int | None = None
    document_title: str
    company: str
    fiscal_year: int
    doc_type: DocumentType
    excerpt: str = ""
    file_path: str | None = None


class GraphEntity(BaseModel):
    name: str
    entity_type: str = "UNKNOWN"
    description: str = ""
    source_paths: list[str] = Field(default_factory=list)


class GraphRelation(BaseModel):
    source: str
    target: str
    description: str = ""
    source_paths: list[str] = Field(default_factory=list)


class GraphQueryResult(BaseModel):
    """Raw adapter result, before it is projected onto the tool surface."""

    query: str
    mode: str
    context: str = ""
    entities: list[GraphEntity] = Field(default_factory=list)
    relations: list[GraphRelation] = Field(default_factory=list)
    sources: list[GraphSource] = Field(default_factory=list)
    unmapped_paths: list[str] = Field(default_factory=list)
    dropped_source_count: int = 0
    degraded: bool = False
    note: str | None = None
    duration_ms: float = 0.0


class GraphContextItem(BaseModel):
    kind: Literal["entity", "relation", "passage"]
    label: str
    text: str = ""


class GraphContext(BaseModel):
    """Tool output: graph items plus page-cited sources."""

    query: str
    mode: str = "off"
    context: str = ""
    items: list[GraphContextItem] = Field(default_factory=list)
    sources: list[GraphSource] = Field(default_factory=list)
    degraded: bool = False
    note: str | None = None
    duration_ms: float = 0.0


class SearchFilters(BaseModel):
    company: str | None = None
    companies: list[str] = Field(default_factory=list)
    doc_types: list[DocumentType] = Field(default_factory=list)
    fiscal_years: list[int] = Field(default_factory=list)
    document_ids: list[UUID] = Field(default_factory=list)


class LightRAGQueryInput(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    limit: int = Field(default=5, ge=1, le=25)
    mode: Literal["local", "global", "hybrid", "naive", "mix"] = "hybrid"
    filters: SearchFilters = Field(default_factory=SearchFilters)


class EvidenceItem(BaseModel):
    evidence_id: str | None = None
    chunk_id: UUID
    document_id: UUID
    document_title: str
    company: str
    doc_type: DocumentType
    fiscal_year: int
    page_number: int
    kind: str = "text"
    excerpt: str
    score: float = 0.0
    source_url: str | None = None


class SearchDocumentsInput(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    limit: int = Field(default=8, ge=1, le=20)


class SearchDocumentsOutput(BaseModel):
    query: str
    results: list[EvidenceItem]
    candidate_count: int
    duration_ms: float


class RetrieveEvidenceInput(BaseModel):
    document_ids: list[UUID] = Field(min_length=1)
    query: str = Field(min_length=2, max_length=1000)
    limit: int = Field(default=6, ge=1, le=20)


class RetrieveEvidenceOutput(BaseModel):
    query: str
    results: list[EvidenceItem]
    denied_document_ids: list[UUID] = Field(default_factory=list)
    duration_ms: float


class ExtractTablesInput(BaseModel):
    document_id: UUID
    pages: list[int] | None = None


class ExtractTablesOutput(BaseModel):
    document_id: UUID
    tables: list[dict[str, Any]]
    count: int


class ComparePeriodsInput(BaseModel):
    metric: str = Field(min_length=2, max_length=200)
    company: str = Field(min_length=1, max_length=255)
    periods: list[int] = Field(default_factory=list)
    limit: int = Field(default=60, ge=1, le=200)
    include_discontinued: bool = False
    include_segments: bool = False


class FactCandidate(BaseModel):
    period: int
    value: float
    unit: str | None = None
    currency: str | None = None
    document_id: UUID
    document_title: str
    document_doc_type: DocumentType | None = None
    document_fiscal_year: int | None = None
    row_label: str | None = None
    column_header: str | None = None
    page_number: int
    quote: str
    table_id: UUID | None = None
    chunk_id: UUID | None = None
    source_kind: str = "table"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    table_caption: str | None = None
    #: ``"discontinued"`` when the table reports a discontinued operation
    #: (Opella, IFRS 5, held for sale). Consolidated revenue/net income
    #: selections must not mix such a row with group figures.
    scope: str | None = None
    verified: bool = False

    @field_validator("unit")
    @classmethod
    def _canonical_unit(cls, value: str | None) -> str | None:
        """Normalize spelling at construction so every comparison sees one token."""
        from app.tools.financial import normalize_unit

        return normalize_unit(value)


class ComparePeriodsOutput(BaseModel):
    metric: str
    company: str
    candidates: list[FactCandidate]
    periods_with_candidates: list[int]
    missing_periods: list[int]
    tables_scanned: int


class VarianceInput(BaseModel):
    previous_value: float
    current_value: float
    decimals: int = Field(default=2, ge=0, le=6)


class VarianceOutput(BaseModel):
    previous_value: float
    current_value: float
    absolute_change: float
    percentage_change: float | None
    direction: Literal["increase", "decrease", "unchanged"]


class VerificationEvidence(BaseModel):
    evidence_id: str
    text: str
    document_id: str | None = None
    page_number: int | None = None


class VerifyClaimInput(BaseModel):
    claim: str = Field(min_length=1, max_length=4000)
    evidence: list[VerificationEvidence] = Field(min_length=1)


class VerifyClaimOutput(BaseModel):
    supported: bool
    status: Literal["verified", "partially_supported", "unsupported"]
    numbers_in_claim: list[str]
    numbers_matched: list[str]
    numbers_missing: list[str]
    evidence_ids: list[str]
    notes: list[str]


class CheckPermissionInput(BaseModel):
    user_id: UUID
    document_id: UUID


class CheckPermissionOutput(BaseModel):
    allowed: bool
    user_id: UUID
    document_id: UUID
    role: str
    required_roles: list[str]
    reason: str


class ToolCallTrace(BaseModel):
    tool: str
    success: bool
    latency_ms: float
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class Citation(BaseModel):
    evidence_id: str
    document_id: UUID
    document_title: str
    company: str
    doc_type: str
    fiscal_year: int
    page_number: int
    excerpt: str
    source_url: str | None = None


class PeriodValue(BaseModel):
    period: int
    value: float | None = None
    unit: str | None = None
    currency: str | None = None
    document_id: UUID | None = None
    document_title: str | None = None
    page_number: int | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    status: str = "verified"


class Variance(BaseModel):
    from_period: int
    to_period: int
    absolute_change: float
    percentage_change: float | None
    direction: str
    formula: str


class MetricComparison(BaseModel):
    metric: str
    periods: list[PeriodValue]
    changes: list[Variance] = Field(default_factory=list)


class SourceRef(BaseModel):
    document_id: UUID
    document_title: str
    page_number: int
    value: float | None = None
    unit: str | None = None
    currency: str | None = None
    evidence_id: str | None = None


class Contradiction(BaseModel):
    metric: str
    period: int
    description: str
    source_a: SourceRef
    source_b: SourceRef
    relative_difference: float | None = None


class Fact(BaseModel):
    statement: str
    metric: str | None = None
    period: int | None = None
    value: float | None = None
    row_label: str | None = None
    unit: str | None = None
    currency: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    status: Literal[
        "verified", "partially_supported", "unsupported", "unverified", "calculation"
    ] = "verified"


class RoutingInfo(BaseModel):
    intent: str
    agents_run: list[str]
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    route_explanation: str = ""


class ResearchAnswer(BaseModel):
    question: str
    headline: str
    summary: str
    refusal: bool = False
    verified_facts: list[Fact] = Field(default_factory=list)
    comparisons: list[MetricComparison] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    interpretations: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    routing: RoutingInfo
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    model: str | None = None
    latency_ms: int | None = None


class ResearchQueryRequest(BaseModel):
    question: str = Field(min_length=5, max_length=2000)
    filters: SearchFilters = Field(default_factory=SearchFilters)


class ResearchQueryOut(BaseModel):
    id: UUID
    question: str
    answer: ResearchAnswer | None
    status: str
    intent: str | None
    model: str | None
    latency_ms: int | None
    tool_trace: list[dict[str, Any]]
    error: str | None
    created_at: datetime


class ResearchHistoryOut(BaseModel):
    items: list[ResearchQueryOut]
    total: int
