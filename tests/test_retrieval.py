"""Retrieval ordering and determinism tests.

The dense branch must return chunks ordered by cosine distance (ascending) and
the lexical branch by ts_rank_cd (descending). Without an explicit ORDER BY the
planner returns heap order, so reciprocal rank fusion receives arbitrary ranks.
"""

import uuid

import numpy as np
import pytest

from app.db.models import Chunk, Document, DocumentStatus, DocumentType, UserRole
from app.ingestion.embeddings import get_embedder
from app.retrieval.service import _dense_stmt, _lexical_stmt, hybrid_search
from app.schemas.research import SearchFilters

pytestmark = pytest.mark.integration


def _document(session, company: str = "Schneider Electric", year: int = 2024) -> Document:
    suffix = uuid.uuid4().hex
    document = Document(
        title=f"Schneider Electric Annual Report {year}",
        company=company,
        ticker="SU",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=year,
        source_url="https://example.com/report.pdf",
        file_path=f"/tmp/{suffix}.pdf",
        file_hash=suffix,
        status=DocumentStatus.READY,
        allowed_roles=UserRole.all_values(),
    )
    session.add(document)
    session.flush()
    return document


def _chunk(
    session,
    document: Document,
    index: int,
    content: str,
    embedding: list[float] | None,
) -> Chunk:
    chunk = Chunk(
        document_id=document.id,
        page_number=index + 1,
        chunk_index=index,
        kind="text",
        content=content,
        embedding=embedding,
    )
    session.add(chunk)
    return chunk


def _orthogonal(vector: list[float], reference: list[float]) -> list[float]:
    out = np.asarray(vector, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    out = out - float(out @ ref) * ref
    return (out / np.linalg.norm(out)).tolist()


def test_dense_branch_orders_by_cosine_distance(db_session, users):
    """Chunks inserted far-to-near must come back nearest-first."""
    user = users[UserRole.EQUITY_ANALYST]
    document = _document(db_session)
    query = "revenue growth margin 2024"
    query_vector = get_embedder().embed_query(query)
    unrelated = get_embedder().embed_query("employees workforce headcount")

    # Inserted far-to-near: heap order is the opposite of distance order.
    far = _chunk(
        db_session, document, 0, "Employees totalled 150,000 people.",
        [-value for value in query_vector],
    )
    middle = _chunk(
        db_session, document, 1, "Net income was 4,200 million euros.",
        _orthogonal(unrelated, query_vector),
    )
    near = _chunk(db_session, document, 2, "Revenue was 48,200 million euros.", query_vector)
    db_session.commit()

    rows = db_session.execute(
        _dense_stmt(user, query_vector, SearchFilters()).limit(50)
    ).all()
    distances = [row[2] for row in rows]
    ordered_ids = [row[0].id for row in rows]

    assert distances == sorted(distances), "dense branch is not ordered by distance"
    assert ordered_ids[0] == near.id
    assert ordered_ids[-1] == far.id


def test_lexical_branch_orders_by_rank(db_session, users):
    """The chunk with the highest ts_rank_cd must come first, not the oldest."""
    user = users[UserRole.EQUITY_ANALYST]
    document = _document(db_session)
    embedding = get_embedder().embed_query("revenue growth margin")

    low = _chunk(db_session, document, 0, "Revenue was 48,200 million euros.", embedding)
    high = _chunk(
        db_session,
        document,
        1,
        "Revenue revenue revenue revenue revenue growth and revenue margin.",
        embedding,
    )
    db_session.commit()

    rows = db_session.execute(_lexical_stmt(user, "revenue", SearchFilters()).limit(50)).all()
    ranks = [row[2] for row in rows]
    ordered_ids = [row[0].id for row in rows]

    assert ranks == sorted(ranks, reverse=True), "lexical branch is not ordered by rank"
    assert ordered_ids[0] == high.id
    assert ordered_ids[-1] == low.id


def test_hybrid_search_is_deterministic(db_session, users):
    """Same query and filters must yield the same chunk order on every run."""
    user = users[UserRole.EQUITY_ANALYST]
    document = _document(db_session)
    embedder = get_embedder()

    texts = [
        "Revenue was 48,200 million euros in 2024.",
        "Revenue grew to 45,000 million euros in 2023 on strong demand.",
        "Net income reached 4,200 million euros and revenue was solid.",
        "Employees totalled 150,000 people across 40 countries.",
        "The group revenue outlook mentions margin and revenue growth.",
    ]
    for index, text in enumerate(texts):
        _chunk(db_session, document, index, text, embedder.embed_query(text))
    db_session.commit()

    first, _, _ = hybrid_search(
        db_session, user, "revenue growth", filters=SearchFilters(company="Schneider Electric"),
        limit=5,
    )
    second, _, _ = hybrid_search(
        db_session, user, "revenue growth", filters=SearchFilters(company="Schneider Electric"),
        limit=5,
    )

    assert first, "expected at least one result"
    assert [item.chunk_id for item in first] == [item.chunk_id for item in second]
    assert [item.score for item in first] == [item.score for item in second]
