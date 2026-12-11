from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.models import User
from app.db.session import get_db
from app.schemas.research import (
    ResearchHistoryOut,
    ResearchQueryOut,
    ResearchQueryRequest,
)
from app.services.research_service import ResearchService, get_history, get_query
from app.tools.service import tool_schemas

router = APIRouter(prefix="/research", tags=["research"])


def _to_out(query) -> ResearchQueryOut:  # type: ignore[no-untyped-def]
    from app.schemas.research import ResearchAnswer

    return ResearchQueryOut(
        id=query.id,
        question=query.question,
        answer=ResearchAnswer.model_validate(query.answer) if query.answer else None,
        status=query.status,
        intent=query.intent,
        model=query.model,
        latency_ms=query.latency_ms,
        tool_trace=query.tool_trace or [],
        error=query.error,
        created_at=query.created_at,
    )


@router.post("/query", response_model=ResearchQueryOut)
def research_query(
    payload: ResearchQueryRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ResearchQueryOut:
    service = ResearchService(db)
    query = service.ask(user, payload)
    return _to_out(query)


@router.get("/history", response_model=ResearchHistoryOut)
def research_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ResearchHistoryOut:
    items, total = get_history(db, user, limit=limit, offset=offset)
    return ResearchHistoryOut(items=[_to_out(q) for q in items], total=total)


@router.get("/tools")
def tools(user: User = Depends(get_current_user)) -> dict:
    return {"tools": tool_schemas()}


@router.get("/{query_id}", response_model=ResearchQueryOut)
def research_detail(
    query_id: UUID,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ResearchQueryOut:
    return _to_out(get_query(db, user, query_id))
