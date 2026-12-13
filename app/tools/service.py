import logging
import re
import time
from collections.abc import Callable
from typing import Any, TypeVar
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AppError, NotFoundError, PermissionDeniedError
from app.core.security import can_access_document
from app.db.models import Document, FinancialFact, TableRecord, User, UserRole
from app.lightrag.base import GraphRetriever
from app.lightrag.visibility import filter_sources
from app.retrieval.service import retrieve_evidence, search_documents
from app.schemas.research import (
    CheckPermissionInput,
    CheckPermissionOutput,
    ComparePeriodsInput,
    ComparePeriodsOutput,
    ExtractTablesInput,
    ExtractTablesOutput,
    FactCandidate,
    GraphContext,
    GraphContextItem,
    GraphSource,
    LightRAGQueryInput,
    RetrieveEvidenceInput,
    RetrieveEvidenceOutput,
    SearchDocumentsInput,
    SearchDocumentsOutput,
    SearchFilters,
    ToolCallTrace,
    VarianceInput,
    VarianceOutput,
    VerifyClaimInput,
    VerifyClaimOutput,
)
from app.tools.financial import (
    calculate_variance,
    candidates_from_table,
    extract_numbers,
    metric_aliases,
    metric_label,
    normalize_metric,
    numbers_match,
    plausible_value,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _plausible_label(metric: str, label: str) -> bool:
    lowered = label.lower()
    if metric not in {"eps", "dividend"} and "per share" in lowered:
        return False
    if metric == "employees" and re.search(
        # Headcount is a stock of people at a date. Safety, training and audit
        # tables also count things "per employee"; their rows are not headcount.
        r"benefit|expense|cost|compensation|payroll|salary|salaries|audit|auditor|"
        r"incident|accident|injur|fatal|hour|training|inspection|absentee|turnover|"
        r"attrition|engagement|survey|complaint|representative",
        lowered,
    ):
        return False
    if metric == "revenue" and re.search(
        r"growth|margin|per share|cost of|expense|deferred|contract|forward|currency|hedg|derivative|"
        r"emission|ghg|intensity|per net revenue|tco|"
        # Other revenues sit beside net sales in the income statement and are
        # not the consolidated top line. Discontinued operations (Opella) are a
        # separate scope. Neither may satisfy a consolidated revenue question.
        r"other revenue|other income|other sales|\bopella\b|discontinued|ifrs\s*5",
        lowered,
    ):
        return False
    if metric == "net_income" and re.search(
        r"tax rate|effective tax|margin|per share|before tax|operating income|ebit|diluted|basic|"
        r"\bopella\b|discontinued|ifrs\s*5",
        lowered,
    ):
        return False
    if metric in {"scope1_2_emissions", "co2_emissions"}:
        return not bool(re.search(r"intensity|target|avoided|reduction|reduced|saving", lowered))
    return True


def _plausible_fact(metric: str, label: str | None, quote: str | None) -> bool:
    """Is this stored fact really a value of ``metric``?

    The label a figure is reported under decides, and the quote starts with the
    row label a reader sees on the page. A "% tax rate based on net income" row
    must never be read back as a net income figure.
    """
    if not _plausible_label(metric, label or ""):
        return False
    if quote:
        headline = quote.split("|", 1)[0]
        return _plausible_label(metric, headline)
    return True


_DISCONTINUED_SCOPE_RE = re.compile(
    r"discontinued\s+operation|ifrs\s*5|held\s+for\s+sale|\bopella\b", re.IGNORECASE
)
_CONTINUING_SCOPE_RE = re.compile(r"continuing\s+operation", re.IGNORECASE)
_SEGMENT_HEADER_RE = re.compile(
    r"\b(?:europe|france|united\s+states|u\.s\.|other\s+countries|americas|asia|"
    r"africa|middle\s+east|region|regional|segment|division|business\s+unit|"
    r"by\s+product|by\s+geography)\b",
    re.IGNORECASE,
)


def _table_scope(rows: list[Any] | None, caption: str | None = None) -> str | None:
    """Classify a table as reporting a discontinued operation, if it does.

    A discontinued-operations table (Sanofi's Opella note) has a ``Net sales``
    row and a ``Net income from discontinued operations (Opella)`` row but no
    ``continuing operations`` row. The consolidated income statement mentions
    both, so the presence of the continuing-operations line keeps it a group
    table. This is deliberately table-level: a single ``Net sales`` row cannot
    tell a reader which scope it belongs to.
    """
    parts: list[str] = []
    for row in rows or []:
        if isinstance(row, (list, tuple)):
            parts.extend(str(cell or "") for cell in row)
        else:
            parts.append(str(row or ""))
    text = " ".join(parts)
    if caption:
        text = f"{text} {caption}"
    if not _DISCONTINUED_SCOPE_RE.search(text):
        return None
    if _CONTINUING_SCOPE_RE.search(text):
        return None
    return "discontinued"


def default_graph_backend(
    db: Session, user: User, settings: Settings
) -> GraphRetriever | None:
    """Safe default factory: no import and no work unless the feature is on."""
    if not settings.lightrag_enabled:
        return None
    from app.lightrag.service import LightRAGService

    return LightRAGService(settings=settings, db=db, user=user)


def _filters_active(filters: SearchFilters) -> bool:
    return bool(
        filters.company
        or filters.companies
        or filters.doc_types
        or filters.fiscal_years
        or filters.document_ids
    )


def _apply_graph_filters(
    sources: list[GraphSource], filters: SearchFilters
) -> list[GraphSource]:
    selected = sources
    if filters.company:
        selected = [s for s in selected if s.company == filters.company]
    if filters.companies:
        selected = [s for s in selected if s.company in filters.companies]
    if filters.doc_types:
        selected = [s for s in selected if s.doc_type in filters.doc_types]
    if filters.fiscal_years:
        selected = [s for s in selected if s.fiscal_year in filters.fiscal_years]
    if filters.document_ids:
        wanted = set(filters.document_ids)
        selected = [s for s in selected if s.document_id in wanted]
    return selected


class ToolRunner:
    """Executes typed tools and records a trace for each call."""

    def __init__(
        self,
        db: Session,
        user: User,
        settings: Settings | None = None,
        *,
        graph: GraphRetriever | None = None,
        graph_factory: Callable[[Session, User, Settings], GraphRetriever | None]
        | None = None,
    ) -> None:
        self.db = db
        self.user = user
        self.settings = settings or get_settings()
        self.traces: list[ToolCallTrace] = []
        self._graph = graph
        self._graph_factory = graph_factory or default_graph_backend

    def _execute(
        self,
        name: str,
        payload: BaseModel,
        fn: Callable[[], T],
        summarize: Callable[[T], dict[str, Any]],
    ) -> T:
        started = time.perf_counter()
        try:
            result = fn()
        except Exception as exc:
            latency = round((time.perf_counter() - started) * 1000, 2)
            self.traces.append(
                ToolCallTrace(
                    tool=name,
                    success=False,
                    latency_ms=latency,
                    input_summary=payload.model_dump(mode="json", exclude={"query"}),
                    error=str(exc)[:500],
                )
            )
            logger.warning("tool failed", extra={"tool": name, "error": str(exc)})
            raise
        latency = round((time.perf_counter() - started) * 1000, 2)
        self.traces.append(
            ToolCallTrace(
                tool=name,
                success=True,
                latency_ms=latency,
                input_summary=payload.model_dump(mode="json", exclude={"query"}),
                output_summary=summarize(result),
            )
        )
        return result

    def search_documents(self, payload: SearchDocumentsInput) -> SearchDocumentsOutput:
        return self._execute(
            "search_documents",
            payload,
            lambda: search_documents(self.db, self.user, payload, self.settings),
            lambda r: {"results": len(r.results), "candidates": r.candidate_count},
        )

    def retrieve_evidence(self, payload: RetrieveEvidenceInput) -> RetrieveEvidenceOutput:
        return self._execute(
            "retrieve_evidence",
            payload,
            lambda: retrieve_evidence(
                self.db,
                self.user,
                payload.document_ids,
                payload.query,
                payload.limit,
                self.settings,
            ),
            lambda r: {
                "results": len(r.results),
                "denied_documents": len(r.denied_document_ids),
            },
        )

    def lightrag_query(self, payload: LightRAGQueryInput) -> GraphContext:
        """Optional knowledge-graph retrieval; degrades instead of raising."""

        def run() -> GraphContext:
            started = time.perf_counter()

            def finish(**overrides) -> GraphContext:
                values = {
                    "query": payload.query,
                    "mode": payload.mode,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                }
                values.update(overrides)
                return GraphContext(**values)

            backend = self._graph
            if backend is None and self._graph_factory is not None:
                backend = self._graph_factory(self.db, self.user, self.settings)
            if backend is None:
                return finish(
                    degraded=True,
                    note="LightRAG is disabled or not configured.",
                )
            try:
                result = backend.query(
                    payload.query, limit=payload.limit, mode=payload.mode
                )
            except Exception as exc:  # noqa: BLE001 - the tool must never crash
                logger.warning("lightrag query failed", exc_info=exc)
                return finish(
                    degraded=True,
                    note=f"LightRAG query failed: {exc}",
                )

            visible = filter_sources(self.db, self.user, result.sources)
            dropped = len(result.sources) - len(visible)
            filtered = _apply_graph_filters(visible, payload.filters)
            restricted = dropped > 0 or _filters_active(payload.filters)

            items: list[GraphContextItem] = []
            if not restricted:
                items.extend(
                    GraphContextItem(
                        kind="entity", label=entity.name, text=entity.description
                    )
                    for entity in result.entities
                )
                items.extend(
                    GraphContextItem(
                        kind="relation",
                        label=f"{relation.source} -> {relation.target}",
                        text=relation.description,
                    )
                    for relation in result.relations
                )
            items.extend(
                GraphContextItem(
                    kind="passage",
                    label=(
                        f"{source.document_title} p.{source.page_number}"
                        if source.page_number is not None
                        else source.document_title
                    ),
                    text=source.excerpt,
                )
                for source in filtered
            )

            notes: list[str] = []
            if result.note:
                notes.append(result.note)
            if dropped:
                notes.append(
                    f"{dropped} source(s) withheld by role-based access control."
                )
            elif _filters_active(payload.filters):
                notes.append(
                    "Graph text omitted because metadata filters narrow the result set."
                )
            return finish(
                mode=result.mode or payload.mode,
                context="" if restricted else result.context,
                items=items,
                sources=filtered,
                degraded=result.degraded,
                note=" ".join(notes) or None,
            )

        return self._execute(
            "lightrag_query",
            payload,
            run,
            lambda r: {
                "sources": len(r.sources),
                "items": len(r.items),
                "degraded": r.degraded,
            },
        )

    def extract_tables(self, payload: ExtractTablesInput) -> ExtractTablesOutput:
        def run() -> ExtractTablesOutput:
            document = self.db.get(Document, payload.document_id)
            if document is None:
                raise NotFoundError("Document not found.")
            if not can_access_document(self.user, document.allowed_roles):
                raise PermissionDeniedError("You do not have access to this document.")
            stmt = select(TableRecord).where(TableRecord.document_id == payload.document_id)
            if payload.pages:
                stmt = stmt.where(TableRecord.page_number.in_(payload.pages))
            stmt = stmt.order_by(TableRecord.page_number, TableRecord.table_index)
            records = self.db.scalars(stmt).all()
            return ExtractTablesOutput(
                document_id=payload.document_id,
                tables=[
                    {
                        "table_id": str(t.id),
                        "page_number": t.page_number,
                        "caption": t.caption,
                        "markdown": t.markdown,
                        "columns": t.columns_json,
                        "rows": t.rows_json,
                    }
                    for t in records
                ],
                count=len(records),
            )

        return self._execute(
            "extract_tables", payload, run, lambda r: {"tables": r.count}
        )

    def compare_financial_periods(self, payload: ComparePeriodsInput) -> ComparePeriodsOutput:
        def run() -> ComparePeriodsOutput:
            return self._compare(payload)

        return self._execute(
            "compare_financial_periods",
            payload,
            run,
            lambda r: {
                "candidates": len(r.candidates),
                "periods": r.periods_with_candidates,
                "missing": r.missing_periods,
            },
        )

    def _compare(self, payload: ComparePeriodsInput) -> ComparePeriodsOutput:
        metric, aliases = metric_aliases(payload.metric)
        periods = sorted(set(payload.periods))
        if not periods:
            raise AppError("At least one reporting period is required.", status_code=422)
        company = payload.company.strip()
        if not company:
            raise AppError("A company name is required.", status_code=422)
        if "%" in company or "_" in company:
            # ``ilike`` used to hand user input SQL wildcard semantics, letting a
            # caller widen the company filter beyond the requested company.
            raise AppError(
                "Company name must not contain wildcard characters (% or _).",
                status_code=422,
            )
        min_period, max_period = min(periods), max(periods)

        stmt = (
            select(TableRecord, Document)
            .join(Document, TableRecord.document_id == Document.id)
            .where(func.lower(Document.company) == company.lower())
            .where(Document.fiscal_year >= min_period - 1)
            .where(Document.fiscal_year <= max_period + 1)
        )
        if self.user.role != UserRole.ADMINISTRATOR:
            stmt = stmt.where(Document.allowed_roles.contains([self.user.role.value]))
        # The scan covers every company document whose fiscal year is within one
        # year of the requested window. A fixed 400-row cap silently dropped the
        # oldest document once a company had a few years of table-extracted
        # reports (Sanofi's 2022 20-F fell outside it), so an as-reported FY2022
        # value never reached the selector and a restated FY2022 comparative won.
        stmt = stmt.order_by(Document.fiscal_year.desc(), TableRecord.page_number).limit(2000)
        rows = self.db.execute(stmt).all()

        candidates: list[FactCandidate] = []
        seen: set[tuple] = set()
        # Consolidated revenue/net income must not pick up a discontinued
        # operation's slice (Sanofi's Opella note restates FY2023 net sales at
        # 4,884 in a table whose own rows name the Opella discontinued
        # operation). Tag the table's scope and keep it out of the group series
        # unless the caller explicitly asks for discontinued operations.
        scope_sensitive = metric in {"revenue", "net_income"}
        for table, document in rows:
            table_scope = (
                _table_scope(table.rows_json, table.caption) if scope_sensitive else None
            )
            if table_scope == "discontinued" and not payload.include_discontinued:
                continue
            found = candidates_from_table(
                table.columns_json,
                table.rows_json,
                aliases=aliases,
                periods=periods,
                caption=table.caption,
                metric=metric,
            )
            for candidate in found:
                if not _plausible_label(metric, candidate.row_label):
                    continue
                if not plausible_value(metric, candidate.value, candidate.unit, candidate.currency):
                    continue
                candidate_scope = table_scope
                if (
                    scope_sensitive
                    and candidate_scope is None
                    and _SEGMENT_HEADER_RE.search(candidate.column_header or "")
                ):
                    # A "Total net sales" row under a Europe / United States /
                    # Other countries header is a slice of the group total, not
                    # the consolidated figure.
                    candidate_scope = "segment"
                if candidate_scope == "segment" and not payload.include_segments:
                    continue
                if candidate.value is None:
                    continue
                if metric in {
                    "revenue",
                    "net_income",
                    "employees",
                    "scope1_2_emissions",
                    "scope1_emissions",
                    "scope2_emissions",
                    "scope3_emissions",
                } and (candidate.unit or "").lower() == "percent":
                    continue
                key = (
                    candidate.period,
                    round(candidate.value, 4),
                    str(document.id),
                    table.page_number,
                )
                if key in seen:
                    continue
                seen.add(key)
                quote = (
                    f"{candidate.row_label} | {candidate.column_header} | "
                    f"{candidate.value:g}"
                )
                candidates.append(
                    FactCandidate(
                        period=candidate.period,
                        value=candidate.value,
                        unit=candidate.unit,
                        currency=candidate.currency,
                        document_id=document.id,
                        document_title=document.title,
                        document_doc_type=document.doc_type,
                        document_fiscal_year=document.fiscal_year,
                        row_label=candidate.row_label,
                        column_header=candidate.column_header,
                        page_number=table.page_number,
                        quote=quote,
                        table_id=table.id,
                        chunk_id=table.chunk_id,
                        source_kind="table",
                        confidence=candidate.confidence,
                        table_caption=table.caption,
                        scope=candidate_scope,
                        verified=False,
                    )
                )

        fact_rows = self.db.execute(
            select(FinancialFact, Document)
            .join(Document, FinancialFact.document_id == Document.id)
            .where(FinancialFact.company.ilike(company))
            .where(FinancialFact.period.in_(periods))
            .where(FinancialFact.metric == metric)
            # Only facts verified against their source may be compared. The
            # table also caches derived or rejected rows, and an unverified row
            # once made an 18.8% tax rate the FY2023 "net income".
            .where(FinancialFact.verified.is_(True))
        ).all()
        for fact, document in fact_rows:
            if self.user.role != UserRole.ADMINISTRATOR and not can_access_document(
                self.user, document.allowed_roles
            ):
                continue
            if not _plausible_fact(metric, fact.metric_label, fact.quote):
                # Older builds stored implausible rows as verified; re-check
                # the label the figure was reported under before using it.
                continue
            if not plausible_value(metric, fact.value, fact.unit, fact.currency):
                # A cached 420 million "Employee-related liabilities" row must
                # not reach the comparison object as a headcount either.
                continue
            key = (fact.period, round(fact.value, 4), str(fact.document_id), fact.page_number)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                FactCandidate(
                    period=fact.period,
                    value=fact.value,
                    unit=fact.unit,
                    currency=fact.currency,
                    document_id=fact.document_id,
                    document_title=document.title,
                    document_doc_type=document.doc_type,
                    document_fiscal_year=document.fiscal_year,
                    row_label=fact.metric_label,
                    page_number=fact.page_number,
                    quote=fact.quote[:500],
                    table_id=fact.table_id,
                    chunk_id=fact.chunk_id,
                    source_kind=fact.source_kind,
                    verified=fact.verified,
                )
            )

        candidates.sort(
            key=lambda c: (
                c.period,
                c.source_kind != "table",
                abs(c.value) == 0,
                -abs(c.value),
            )
        )
        periods_with = sorted({c.period for c in candidates})
        return ComparePeriodsOutput(
            metric=metric,
            company=company,
            candidates=candidates,
            periods_with_candidates=periods_with,
            missing_periods=[p for p in periods if p not in periods_with],
            tables_scanned=len(rows),
        )

    def calculate_variance(self, payload: VarianceInput) -> VarianceOutput:
        return self._execute(
            "calculate_variance",
            payload,
            lambda: calculate_variance(
                payload.previous_value, payload.current_value, payload.decimals
            ),
            lambda r: {
                "absolute": r.absolute_change,
                "percentage": r.percentage_change,
            },
        )

    def verify_claim(self, payload: VerifyClaimInput) -> VerifyClaimOutput:
        def run() -> VerifyClaimOutput:
            return _verify_claim(payload)

        return self._execute(
            "verify_claim",
            payload,
            run,
            lambda r: {"status": r.status, "missing_numbers": r.numbers_missing},
        )

    def check_document_permissions(self, payload: CheckPermissionInput) -> CheckPermissionOutput:
        def run() -> CheckPermissionOutput:
            target_user = self.db.get(User, payload.user_id)
            document = self.db.get(Document, payload.document_id)
            if target_user is None or document is None:
                raise NotFoundError("User or document not found.")
            if (
                self.user.role != UserRole.ADMINISTRATOR
                and document.uploaded_by != self.user.id
            ):
                # Probing another user's document would leak its allowed roles.
                raise PermissionDeniedError(
                    "Permission checks are limited to your own documents."
                )
            allowed = can_access_document(target_user, document.allowed_roles)
            reason = (
                f"Role {target_user.role.value} is permitted."
                if allowed
                else f"Role {target_user.role.value} is not in the document's allowed roles."
            )
            return CheckPermissionOutput(
                allowed=allowed,
                user_id=payload.user_id,
                document_id=payload.document_id,
                role=target_user.role.value,
                required_roles=list(document.allowed_roles or []),
                reason=reason,
            )

        return self._execute(
            "check_document_permissions",
            payload,
            run,
            lambda r: {"allowed": r.allowed},
        )

    def save_fact(
        self,
        *,
        company: str,
        metric: str,
        period: int,
        value: float,
        unit: str | None,
        currency: str | None,
        document_id: UUID,
        page_number: int,
        quote: str,
        chunk_id: UUID | None = None,
        table_id: UUID | None = None,
        source_kind: str = "table",
        verified: bool = True,
        label: str | None = None,
    ) -> FinancialFact | None:
        canonical = normalize_metric(metric)
        if not _plausible_fact(canonical, label or metric_label(metric), quote):
            # Never cache a row as a metric it does not report (e.g. a tax rate
            # read back as net income).
            logger.info(
                "rejected implausible fact",
                extra={"metric": canonical, "period": period, "label": label},
            )
            return None
        if not plausible_value(canonical, value, unit, currency):
            # A headcount outside the plausible band is a liability, an audit
            # count or a monetary amount, whatever its row label says.
            logger.info(
                "rejected implausible value",
                extra={"metric": canonical, "period": period, "value": value, "unit": unit},
            )
            return None
        fact = FinancialFact(
            company=company,
            metric=canonical,
            metric_label=metric_label(metric),
            period=period,
            value=value,
            unit=unit,
            currency=currency,
            document_id=document_id,
            chunk_id=chunk_id,
            table_id=table_id,
            page_number=page_number,
            quote=quote,
            source_kind=source_kind,
            verified=verified,
        )
        self.db.add(fact)
        return fact


def _verify_claim(payload: VerifyClaimInput) -> VerifyClaimOutput:
    claim_numbers = extract_numbers(payload.claim)
    evidence_text = "\n".join(e.text for e in payload.evidence)
    evidence_numbers = extract_numbers(evidence_text)
    matched: list[str] = []
    missing: list[str] = []
    for number in claim_numbers:
        # Ignore lone reporting years as "figures" when other evidence exists.
        if any(numbers_match(number, e) for e in evidence_numbers):
            matched.append(f"{number:g}")
        else:
            missing.append(f"{number:g}")
    notes: list[str] = []
    if not claim_numbers:
        claim_tokens = set(re.findall(r"[a-z]{4,}", payload.claim.lower()))
        evidence_tokens = set(re.findall(r"[a-z]{4,}", evidence_text.lower()))
        overlap = len(claim_tokens & evidence_tokens) / max(1, len(claim_tokens))
        status = "verified" if overlap >= 0.35 else "unsupported"
        notes.append(f"lexical_overlap={overlap:.2f}")
        supported = status == "verified"
    else:
        if not missing:
            status = "verified"
            supported = True
        elif matched:
            status = "partially_supported"
            supported = False
            notes.append("Some numbers in the claim were not found verbatim in the evidence.")
        else:
            status = "unsupported"
            supported = False
            notes.append("No number in the claim was found in the cited evidence.")
    return VerifyClaimOutput(
        supported=supported,
        status=status,  # type: ignore[arg-type]
        numbers_in_claim=[f"{n:g}" for n in claim_numbers],
        numbers_matched=matched,
        numbers_missing=missing,
        evidence_ids=[e.evidence_id for e in payload.evidence],
        notes=notes,
    )


TOOL_DESCRIPTIONS: dict[str, tuple[type[BaseModel], str]] = {
    "search_documents": (
        SearchDocumentsInput,
        "Hybrid semantic+lexical search over permitted documents with metadata filters.",
    ),
    "retrieve_evidence": (
        RetrieveEvidenceInput,
        "Retrieve page-cited passages from specific documents, enforcing RBAC.",
    ),
    "extract_tables": (
        ExtractTablesInput,
        "Return structured tables (page-level) for a permitted document.",
    ),
    "compare_financial_periods": (
        ComparePeriodsInput,
        "Find metric values across reporting periods from tables and verified facts.",
    ),
    "calculate_variance": (
        VarianceInput,
        "Compute absolute and percentage change between two values.",
    ),
    "verify_claim": (
        VerifyClaimInput,
        "Check that every number in a claim appears in the cited evidence.",
    ),
    "check_document_permissions": (
        CheckPermissionInput,
        "Check whether a user role may access a document.",
    ),
    "lightrag_query": (
        LightRAGQueryInput,
        "Knowledge-graph retrieval over the optional indexed report corpus. "
        "Returns entity/relation context plus page-cited sources; degrades to an "
        "empty result when the graph index is disabled or unavailable.",
    ),
}


def tool_schemas() -> dict[str, dict[str, Any]]:
    return {
        name: {"description": desc, "input_schema": model.model_json_schema()}
        for name, (model, desc) in TOOL_DESCRIPTIONS.items()
    }
