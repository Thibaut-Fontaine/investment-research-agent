import logging
import time
from uuid import UUID

from langsmith import traceable
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents.context import ResearchContext
from app.agents.graph import run_graph
from app.agents.llm import LLMClient, get_llm
from app.agents.planner import CorpusContext
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError, ValidationAppError
from app.core.security import visibility_filter
from app.db.models import Document, DocumentStatus, ResearchQuery, User
from app.schemas.research import ResearchAnswer, ResearchQueryRequest, SearchFilters
from app.tools.service import ToolRunner

logger = logging.getLogger(__name__)


def build_corpus_context(db: Session, user: User) -> CorpusContext:
    rows = db.execute(
        select(Document.company, Document.fiscal_year, Document.doc_type)
        .where(Document.status == DocumentStatus.READY)
        .where(visibility_filter(user.role))
    ).all()
    companies: dict[str, set[int]] = {}
    doc_types: set[str] = set()
    for company, year, doc_type in rows:
        companies.setdefault(company, set()).add(int(year))
        doc_types.add(doc_type.value if hasattr(doc_type, "value") else str(doc_type))
    return CorpusContext(
        companies={k: sorted(v) for k, v in sorted(companies.items())},
        doc_types=sorted(doc_types),
    )


def validate_company_filters(filters: SearchFilters, corpus: CorpusContext) -> None:
    """Reject company filters outside the visible corpus.

    Company names must match a canonical corpus name exactly: a wildcard such
    as ``%`` or an unknown name must never reach the retrieval SQL.
    """
    known = set(corpus.companies)
    for company in [filters.company, *filters.companies]:
        if company and company not in known:
            raise ValidationAppError(
                f"Company '{company}' is not available in the permitted corpus."
            )


class ResearchService:
    def __init__(
        self,
        db: Session,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.llm = llm or get_llm(self.settings)

    @traceable(name="investment_research", run_type="chain")
    def ask(self, user: User, request: ResearchQueryRequest) -> ResearchQuery:
        started = time.perf_counter()
        corpus = build_corpus_context(self.db, user)
        validate_company_filters(request.filters, corpus)
        tool = ToolRunner(self.db, user, self.settings)
        ctx = ResearchContext(
            db=self.db,
            user=user,
            settings=self.settings,
            llm=self.llm,
            corpus=corpus,
            tool=tool,
            request_filters=request.filters,
        )
        query = ResearchQuery(
            user_id=user.id,
            question=request.question,
            status="running",
            model=self.llm.model,
        )
        self.db.add(query)
        self.db.commit()
        self.db.refresh(query)
        try:
            state = run_graph(ctx, request.question)  # type: ignore[arg-type]
            answer: ResearchAnswer | None = state.get("answer")
            if answer is None:
                raise AppError("The agent workflow produced no answer.", status_code=500)
            answer.latency_ms = int((time.perf_counter() - started) * 1000)
            query.answer = answer.model_dump(mode="json")
            query.status = "refused" if answer.refusal else "completed"
            query.intent = answer.routing.intent
            query.latency_ms = answer.latency_ms
            query.model = answer.model
            query.tool_trace = [t.model_dump(mode="json") for t in ctx.tool.traces]
            query.error = None
            self.db.commit()
            self.db.refresh(query)
            logger.info(
                "research completed",
                extra={
                    "research_id": str(query.id),
                    "user_role": user.role.value,
                    "intent": answer.routing.intent,
                    "refusal": answer.refusal,
                    "latency_ms": answer.latency_ms,
                    "tool_calls": len(ctx.tool.traces),
                    "llm_calls": ctx.llm_calls,
                },
            )
            return query
        except AppError as exc:
            self._fail(query, str(exc))
            raise
        except Exception as exc:
            logger.exception("research failed", extra={"research_id": str(query.id)})
            self._fail(query, str(exc))
            raise AppError(f"Research workflow failed: {exc}") from exc

    def _fail(self, query: ResearchQuery, error: str) -> None:
        self.db.rollback()
        query = self.db.get(ResearchQuery, query.id)
        if query is not None:
            query.status = "failed"
            query.error = error[:2000]
            query.latency_ms = None
            self.db.commit()


def ask_question(
    db: Session,
    user: User,
    question: str,
    *,
    filters: SearchFilters | None = None,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
) -> ResearchQuery:
    service = ResearchService(db, settings=settings, llm=llm)
    return service.ask(user, ResearchQueryRequest(question=question, filters=filters or SearchFilters()))


def get_history(db: Session, user: User, limit: int = 50, offset: int = 0) -> tuple[list[ResearchQuery], int]:
    total = db.scalar(
        select(func.count(ResearchQuery.id)).where(ResearchQuery.user_id == user.id)
    )
    items = list(
        db.scalars(
            select(ResearchQuery)
            .where(ResearchQuery.user_id == user.id)
            .order_by(ResearchQuery.created_at.desc())
            .limit(limit)
            .offset(offset)
        ).all()
    )
    return items, int(total or 0)


def get_query(db: Session, user: User, query_id: UUID) -> ResearchQuery:
    from app.core.exceptions import NotFoundError, PermissionDeniedError

    query = db.get(ResearchQuery, query_id)
    if query is None:
        raise NotFoundError("Research query not found.")
    if query.user_id != user.id and user.role.value != "administrator":
        raise PermissionDeniedError("This research query belongs to another user.")
    return query
