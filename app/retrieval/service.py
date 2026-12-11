import logging
import time
from collections import defaultdict
from uuid import UUID

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import visibility_filter
from app.db.models import Chunk, Document, DocumentStatus, User
from app.ingestion.embeddings import get_embedder
from app.schemas.research import (
    EvidenceItem,
    RetrieveEvidenceOutput,
    SearchDocumentsInput,
    SearchDocumentsOutput,
    SearchFilters,
)

logger = logging.getLogger(__name__)


def _apply_filters(stmt: Select, filters: SearchFilters) -> Select:
    if filters.company:
        stmt = stmt.where(Document.company == filters.company)
    if filters.companies:
        stmt = stmt.where(Document.company.in_(filters.companies))
    if filters.doc_types:
        stmt = stmt.where(Document.doc_type.in_(filters.doc_types))
    if filters.fiscal_years:
        stmt = stmt.where(Document.fiscal_year.in_(filters.fiscal_years))
    if filters.document_ids:
        stmt = stmt.where(Document.id.in_(filters.document_ids))
    return stmt


def _base_stmt(user: User) -> Select:
    return (
        select(Chunk, Document)
        .join(Document, Chunk.document_id == Document.id)
        .where(Document.status == DocumentStatus.READY)
        .where(visibility_filter(user.role))
    )


def _lexical_stmt(user: User, query: str, filters: SearchFilters) -> Select:
    tsquery = func.websearch_to_tsquery("english", query)
    rank = func.ts_rank_cd(func.to_tsvector("english", Chunk.content), tsquery)
    stmt = (
        _base_stmt(user)
        .add_columns(rank.label("lexical_rank"))
        .where(func.to_tsvector("english", Chunk.content).op("@@")(tsquery))
    )
    # Rank fusion needs a deterministic best-first order; without it .limit()
    # returns heap order and RRF ranks are arbitrary.
    return _apply_filters(stmt, filters).order_by(rank.desc(), Chunk.id)


def _dense_stmt(user: User, query_vector: list[float], filters: SearchFilters) -> Select:
    distance = Chunk.embedding.cosine_distance(query_vector).label("distance")
    stmt = _base_stmt(user).where(Chunk.embedding.is_not(None)).add_columns(distance)
    # Single sort key so pgvector can satisfy the top-k from the HNSW index;
    # a second key would force a full sort. Score ties are broken in Python.
    return _apply_filters(stmt, filters).order_by(distance.asc())


def hybrid_search(
    db: Session,
    user: User,
    query: str,
    *,
    filters: SearchFilters | None = None,
    limit: int = 8,
    candidates: int | None = None,
    settings: Settings | None = None,
    restricted_document_ids: list[UUID] | None = None,
) -> tuple[list[EvidenceItem], int, list[UUID]]:
    """Dense + lexical retrieval fused with reciprocal rank fusion.

    RBAC is enforced in SQL on both branches. Returns (results, candidate_count,
    denied_document_ids).
    """
    cfg = settings or get_settings()
    filters = filters or SearchFilters()
    denied: list[UUID] = []
    if restricted_document_ids:
        visible = set(
            db.scalars(
                select(Document.id)
                .where(Document.id.in_(restricted_document_ids))
                .where(visibility_filter(user.role))
            ).all()
        )
        denied = [doc_id for doc_id in restricted_document_ids if doc_id not in visible]
        if denied and not visible:
            return [], 0, denied
        filters = filters.model_copy(update={"document_ids": list(visible)})

    candidate_limit = candidates or cfg.retrieval_candidates
    query_vector = get_embedder(cfg).embed_query(query)
    dense_rows = db.execute(_dense_stmt(user, query_vector, filters).limit(candidate_limit)).all()
    # The dense ORDER BY carries the distance only (HNSW needs one key), so
    # exact ties come back in arbitrary order. Break them here, before RRF
    # ranks are assigned, to keep the fused result reproducible.
    dense_rows = sorted(dense_rows, key=lambda row: (row[2], row[0].id))
    lexical_rows = db.execute(_lexical_stmt(user, query, filters).limit(candidate_limit)).all()

    scores: dict[UUID, float] = defaultdict(float)
    chunk_map: dict[UUID, tuple[Chunk, Document]] = {}
    for rank, row in enumerate(dense_rows):
        chunk, document = row[0], row[1]
        chunk_map[chunk.id] = (chunk, document)
        scores[chunk.id] += 1.0 / (cfg.rrf_k + rank + 1)
    for rank, row in enumerate(lexical_rows):
        chunk, document = row[0], row[1]
        chunk_map[chunk.id] = (chunk, document)
        scores[chunk.id] += 1.0 / (cfg.rrf_k + rank + 1)

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    results: list[EvidenceItem] = []
    for chunk_id, score in ordered:
        chunk, document = chunk_map[chunk_id]
        results.append(
            EvidenceItem(
                chunk_id=chunk.id,
                document_id=document.id,
                document_title=document.title,
                company=document.company,
                doc_type=document.doc_type,
                fiscal_year=document.fiscal_year,
                page_number=chunk.page_number,
                kind=chunk.kind,
                excerpt=chunk.content[:2400],
                score=round(score, 6),
                source_url=document.source_url,
            )
        )
    candidate_count = len(set(scores))
    return results, candidate_count, denied


def search_documents(
    db: Session,
    user: User,
    payload: SearchDocumentsInput,
    settings: Settings | None = None,
) -> SearchDocumentsOutput:
    started = time.perf_counter()
    results, candidate_count, _ = hybrid_search(
        db,
        user,
        payload.query,
        filters=payload.filters,
        limit=payload.limit,
        settings=settings,
    )
    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info(
        "search_documents",
        extra={
            "user_role": user.role.value,
            "query": payload.query[:200],
            "results": len(results),
            "duration_ms": duration_ms,
        },
    )
    return SearchDocumentsOutput(
        query=payload.query,
        results=results,
        candidate_count=candidate_count,
        duration_ms=duration_ms,
    )


def retrieve_evidence(
    db: Session,
    user: User,
    document_ids: list[UUID],
    query: str,
    limit: int = 6,
    settings: Settings | None = None,
) -> RetrieveEvidenceOutput:
    started = time.perf_counter()
    results, _, denied = hybrid_search(
        db,
        user,
        query,
        filters=SearchFilters(document_ids=document_ids),
        limit=limit,
        settings=settings,
        restricted_document_ids=document_ids,
    )
    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    return RetrieveEvidenceOutput(
        query=query,
        results=results,
        denied_document_ids=denied,
        duration_ms=duration_ms,
    )


def page_text(db: Session, user: User, document_id: UUID, page_number: int) -> tuple[Document, str, list]:
    document = db.get(Document, document_id)
    if document is None:
        from app.core.exceptions import NotFoundError

        raise NotFoundError("Document not found.")
    if not visibility_matches(user, document):
        from app.core.exceptions import PermissionDeniedError

        raise PermissionDeniedError("You do not have access to this document.")
    chunks = db.scalars(
        select(Chunk)
        .where(Chunk.document_id == document_id, Chunk.page_number == page_number)
        .order_by(Chunk.chunk_index)
    ).all()
    text = "\n\n".join(c.content for c in chunks if c.kind == "text")
    tables = [
        {"table_id": str(t.id), "caption": t.caption, "markdown": t.markdown}
        for t in document.tables
        if t.page_number == page_number
    ]
    return document, text, tables


def visibility_matches(user: User, document: Document) -> bool:
    from app.db.models import UserRole

    if user.role == UserRole.ADMINISTRATOR:
        return True
    return user.role.value in (document.allowed_roles or [])


def find_documents(
    db: Session,
    user: User,
    *,
    company: str | None = None,
    doc_type: str | None = None,
    fiscal_year: int | None = None,
) -> list[Document]:
    stmt = select(Document).where(visibility_filter(user.role))
    if company:
        stmt = stmt.where(Document.company == company)
    if doc_type:
        stmt = stmt.where(Document.doc_type == doc_type)
    if fiscal_year:
        stmt = stmt.where(Document.fiscal_year == fiscal_year)
    stmt = stmt.order_by(Document.company, Document.fiscal_year.desc(), Document.doc_type)
    return list(db.scalars(stmt).all())


def list_companies(db: Session, user: User) -> list[str]:
    return list(
        db.scalars(
            select(Document.company)
            .where(visibility_filter(user.role))
            .distinct()
            .order_by(Document.company)
        ).all()
    )
