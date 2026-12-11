import logging

from sqlalchemy import text

from app.db.models import Base
from app.db.session import get_engine

logger = logging.getLogger(__name__)

POST_CREATE_DDL = [
    "CREATE INDEX IF NOT EXISTS ix_chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops)",
    "CREATE INDEX IF NOT EXISTS ix_chunks_fts ON chunks USING gin (to_tsvector('english', content))",
    "CREATE INDEX IF NOT EXISTS ix_tables_fts ON tables USING gin (to_tsvector('english', markdown))",
]


def init_db(drop: bool = False) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        if drop:
            Base.metadata.drop_all(bind=conn)
        Base.metadata.create_all(bind=conn)
        for ddl in POST_CREATE_DDL:
            conn.execute(text(ddl))
    logger.info("database schema ready", extra={"drop": drop})
