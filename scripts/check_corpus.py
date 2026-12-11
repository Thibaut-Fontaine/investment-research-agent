#!/usr/bin/env python
"""Print corpus/index statistics and flag failed or incomplete documents."""

from collections import Counter

from sqlalchemy import func, select

from app.core.logging import configure_logging
from app.db.models import Chunk, Document, DocumentStatus, TableRecord
from app.db.session import get_session_factory


def main() -> None:
    configure_logging("WARNING")
    session = get_session_factory()()
    try:
        rows = session.execute(
            select(
                Document.company,
                func.count(Document.id),
                func.sum(Document.page_count),
                Document.status,
            ).group_by(Document.company, Document.status)
        ).all()
        print(f"{'Company':22} {'Docs':>4} {'Pages':>7} {'Status':>10}")
        for company, docs, pages, status in rows:
            print(f"{company[:22]:22} {docs:4} {int(pages or 0):7} {status.value:>10}")

        chunks = session.scalar(select(func.count(Chunk.id))) or 0
        dense_chunks = (
            session.scalar(select(func.count(Chunk.id)).where(Chunk.embedding.is_not(None))) or 0
        )
        tables = session.scalar(select(func.count(TableRecord.id))) or 0
        docs = session.scalar(select(func.count(Document.id))) or 0
        pages = session.scalar(select(func.coalesce(func.sum(Document.page_count), 0))) or 0
        failed = session.scalars(
            select(Document).where(Document.status == DocumentStatus.FAILED)
        ).all()
        missing_chunks = session.execute(
            select(Document.company, Document.fiscal_year, Document.id)
            .outerjoin(Chunk, Chunk.document_id == Document.id)
            .where(Document.status == DocumentStatus.READY)
            .group_by(Document.id)
            .having(func.count(Chunk.id) == 0)
        ).all()
        by_type = Counter(
            (d.doc_type.value, d.status.value)
            for d in session.scalars(select(Document)).all()
        )
        print(
            f"\nTotal: {docs} documents, {int(pages)} pages, {chunks} chunks "
            f"({dense_chunks} dense), {tables} tables"
        )
        for (doc_type, status), count in sorted(by_type.items()):
            print(f"  {doc_type:14} {status:10} {count}")
        if failed:
            print("\nFAILED DOCUMENTS")
            for document in failed:
                print(f"  {document.company} FY{document.fiscal_year}: {document.error}")
        if missing_chunks:
            print("\nREADY DOCUMENTS WITHOUT CHUNKS")
            for company, year, _ in missing_chunks:
                print(f"  {company} FY{year}")
    finally:
        session.close()


if __name__ == "__main__":
    main()
