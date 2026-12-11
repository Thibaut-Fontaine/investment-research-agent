import logging

from fastapi import APIRouter, Depends
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import Document, DocumentStatus
from app.db.session import get_db

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get("/health")
def health(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    db_ok = True
    document_counts: dict[str, int] = {}
    try:
        db.execute(text("SELECT 1"))
        rows = db.execute(
            select(Document.status, func.count(Document.id)).group_by(Document.status)
        ).all()
        document_counts = {
            (status.value if hasattr(status, "value") else str(status)): count
            for status, count in rows
        }
    except Exception as exc:
        db_ok = False
        logger.error("health database check failed", extra={"error": str(exc)[:300]})

    return {
        "status": "ok" if db_ok else "degraded",
        "version": settings.version,
        "environment": settings.environment,
        "database": "ok" if db_ok else "unavailable",
        "documents": document_counts,
        "ready_documents": document_counts.get(DocumentStatus.READY.value, 0),
        "llm_configured": settings.llm_configured,
        "llm_model": settings.llm_model if settings.llm_configured else None,
        "embedding_backend": settings.embedding_backend,
        "langsmith_enabled": settings.langsmith_tracing and bool(settings.langsmith_api_key),
    }
