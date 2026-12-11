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
    chunk_id: uuid.UUID | None = None,
) -> Chunk:
    chunk = Chunk(
        document_id=document.id,
        page_number=index + 1,
        chunk_index=index,
        kind="text",
        content=content,
        embedding=embedding,
    )
    if chunk_id is not None:
        chunk.id = chunk_id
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
    _chunk(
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


def test_dense_order_by_is_a_single_distance_key(users):
    """A chunk-id sort key defeats the pgvector HNSW top-k scan.

    The index can only satisfy the query when ORDER BY is the distance alone;
    adding a second key forces a full sort, which is the M1 regression.
    """
    user = users[UserRole.EQUITY_ANALYST]
    stmt = _dense_stmt(user, [0.1] * 8, SearchFilters()).limit(5)
    sql = str(stmt.compile(compile_kwargs={"literal_binds": True}))
    order_by = sql.upper().split("ORDER BY", 1)[1]

    assert "DISTANCE" in order_by
    assert "CHUNKS.ID" not in order_by, "dense ORDER BY must be distance only for HNSW"


def test_hybrid_search_is_deterministic(db_session, users):
    """The fused order must be distance order with ties broken by chunk id.

    The fixture holds more chunks than the candidate limit: three share the
    best distance (an exact tie) and five are strictly farther apart, so the
    dense branch keeps the whole tie group plus the two nearest of the rest.
    The tie must resolve by chunk id, not by heap order, and both runs must
    return that same sequence.
    """
    user = users[UserRole.EQUITY_ANALYST]
    document = _document(db_session)
    query = "revenue growth"
    query_vector = get_embedder().embed_query(query)
    axis = _orthogonal(get_embedder().embed_query("employees workforce"), query_vector)

    def farther_vector(step: int) -> list[float]:
        base = np.asarray(query_vector, dtype=np.float32)
        offset = np.asarray(axis, dtype=np.float32)
        return (base + step * offset).tolist()

    _tied = [
        _chunk(
            db_session,
            document,
            index,
            f"Segment note {index}.",
            query_vector,
            # Inserted in descending id order so heap order is not id order.
            chunk_id=uuid.UUID(int=24 - index),
        )
        for index in range(5)
    ]
    _farther = [
        _chunk(
            db_session,
            document,
            5 + index,
            f"Segment note {5 + index}.",
            farther_vector(0.05 * (index + 1)),
            chunk_id=uuid.UUID(int=30 + index),
        )
        for index in range(5)
    ]
    db_session.commit()

    expected = [uuid.UUID(int=20 + index) for index in range(5)]
    expected += [uuid.UUID(int=30), uuid.UUID(int=31)]

    def run() -> tuple[list[uuid.UUID], int]:
        results, candidate_count, _ = hybrid_search(
            db_session,
            user,
            query,
            filters=SearchFilters(company="Schneider Electric"),
            limit=7,
            candidates=7,
        )
        return [item.chunk_id for item in results], candidate_count

    first_ids, candidate_count = run()
    second_ids, _ = run()

    assert first_ids == expected, "tied distances must resolve by chunk id"
    assert second_ids == expected
    assert candidate_count == 7
