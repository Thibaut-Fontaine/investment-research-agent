import hashlib
import logging
import shutil
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import ConflictError, IngestionError, NotFoundError
from app.db.models import (
    Chunk,
    Document,
    DocumentStatus,
    DocumentType,
    TableRecord,
    User,
    UserRole,
)
from app.ingestion.embeddings import TextChunk, chunk_table_markdown, chunk_text, get_embedder
from app.ingestion.pdf import parse_pdf

logger = logging.getLogger(__name__)

_INGEST_LOCK = threading.Lock()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pdf_dir(settings: Settings) -> Path:
    path = Path(settings.data_dir) / "pdfs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_document_by_hash(db: Session, file_hash: str) -> Document | None:
    return db.scalar(select(Document).where(Document.file_hash == file_hash))


def register_document(
    db: Session,
    *,
    pdf_path: str | Path,
    title: str,
    company: str,
    ticker: str | None,
    doc_type: DocumentType,
    fiscal_year: int,
    source_url: str | None = None,
    language: str = "en",
    allowed_roles: Sequence[str] | None = None,
    uploaded_by: User | None = None,
    metadata_extra: dict | None = None,
    settings: Settings | None = None,
) -> tuple[Document, bool]:
    """Validate and store the PDF, creating a pending document row.

    Returns (document, should_process). Duplicate files return the existing row.
    """
    cfg = settings or get_settings()
    src = Path(pdf_path)
    if not src.exists():
        raise IngestionError(f"File not found: {src}")
    if src.suffix.lower() != ".pdf":
        raise IngestionError("Only PDF files are supported.")
    with open(src, "rb") as fh:
        if fh.read(5) != b"%PDF-":
            raise IngestionError("The uploaded file is not a valid PDF.")
    file_hash = sha256_file(src)
    existing = find_document_by_hash(db, file_hash)
    if existing is not None:
        if existing.status == DocumentStatus.PROCESSING:
            raise ConflictError("This document is already being processed.")
        return existing, existing.status != DocumentStatus.READY

    permanent = _pdf_dir(cfg) / f"{file_hash[:16]}.pdf"
    if src.resolve() != permanent.resolve():
        shutil.copy2(src, permanent)
    roles = list(allowed_roles) if allowed_roles else UserRole.all_values()
    document = Document(
        title=title,
        company=company,
        ticker=ticker,
        doc_type=doc_type,
        fiscal_year=fiscal_year,
        language=language,
        source_url=source_url,
        file_path=str(permanent),
        file_hash=file_hash,
        status=DocumentStatus.PENDING,
        allowed_roles=roles,
        metadata_json=metadata_extra or {},
        uploaded_by=uploaded_by.id if uploaded_by else None,
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    return document, True


def process_document(
    db: Session,
    document_id: UUID,
    *,
    settings: Settings | None = None,
    force: bool = False,
) -> Document:
    """Parse, chunk, embed and index one registered document."""
    cfg = settings or get_settings()
    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError("Document not found.")
    if document.status == DocumentStatus.READY and not force:
        return document

    with _INGEST_LOCK:
        document.status = DocumentStatus.PROCESSING
        document.error = None
        db.execute(delete(Chunk).where(Chunk.document_id == document.id))
        db.execute(delete(TableRecord).where(TableRecord.document_id == document.id))
        db.commit()
        try:
            do_tables = cfg.extract_tables and (
                not cfg.table_extraction_companies
                or document.company in cfg.table_extraction_companies
            )
            parsed = parse_pdf(
                document.file_path,
                extract_tables=do_tables,
                table_keywords=cfg.table_keyword_list,
            )
            chunks = _build_chunks(parsed, cfg, company=document.company, title=document.title)
            if not chunks:
                raise IngestionError("No indexable text chunks were produced.")
            do_dense = (
                not cfg.dense_embedding_companies
                or document.company in cfg.dense_embedding_companies
            )
            vectors: list[list[float] | None] = [None] * len(chunks)
            embedder = None
            if do_dense:
                embedder = get_embedder(cfg)
                built: list[list[float]] = []
                for start in range(0, len(chunks), cfg.embedding_batch_size):
                    batch = chunks[start : start + cfg.embedding_batch_size]
                    built.extend(embedder.embed_documents([c.content for c in batch]))
                if len(built) != len(chunks):
                    raise IngestionError("Embedding count mismatch.")
                vectors = list(built)

            table_by_key: dict[tuple[int, int], TableRecord] = {}
            for page in parsed.pages:
                for table in page.tables:
                    record = TableRecord(
                        document_id=document.id,
                        page_number=table.page_number,
                        table_index=table.table_index,
                        caption=table.caption,
                        markdown=table.markdown,
                        columns_json=table.columns,
                        rows_json=table.rows,
                    )
                    db.add(record)
                    table_by_key[(table.page_number, table.table_index)] = record
            db.flush()

            chunk_models: list[Chunk] = []
            for chunk, vector in zip(chunks, vectors, strict=True):
                model = Chunk(
                    document_id=document.id,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    kind=chunk.kind,
                    content=chunk.content,
                    token_count=max(1, len(chunk.content) // 4),
                    embedding=vector,
                    metadata_json={
                        "company": document.company,
                        "fiscal_year": document.fiscal_year,
                        "doc_type": document.doc_type.value,
                        "title": document.title,
                    },
                )
                db.add(model)
                chunk_models.append(model)
            db.flush()
            for chunk_model, chunk in zip(chunk_models, chunks, strict=True):
                if chunk.table_key is None:
                    continue
                record = table_by_key.get(chunk.table_key)
                if record is not None and record.chunk_id is None:
                    record.chunk_id = chunk_model.id

            document.page_count = parsed.page_count
            document.status = DocumentStatus.READY
            document.processed_at = datetime.now(timezone.utc)
            document.error = None
            meta = dict(document.metadata_json or {})
            meta["pdf_metadata"] = parsed.metadata
            meta["warnings"] = parsed.warnings[:50]
            meta["chunk_count"] = len(chunk_models)
            meta["table_count"] = len(table_by_key)
            meta["embedding_backend"] = embedder.backend if embedder else None
            meta["embedding_model"] = embedder.model if embedder else None
            meta["dense_indexed"] = do_dense
            meta["tables_extracted"] = do_tables
            meta["pages_without_text"] = sum(1 for p in parsed.pages if not p.has_text)
            document.metadata_json = meta
            db.commit()
            db.refresh(document)
            logger.info(
                "document ingested",
                extra={
                    "document_id": str(document.id),
                    "pages": document.page_count,
                    "chunks": len(chunk_models),
                    "tables": len(table_by_key),
                },
            )
            return document
        except Exception as exc:
            db.rollback()
            failed = db.get(Document, document.id)
            if failed is not None:
                failed.status = DocumentStatus.FAILED
                failed.error = str(exc)[:2000]
                failed.processed_at = datetime.now(timezone.utc)
                db.commit()
            logger.exception("ingestion failed", extra={"document_id": str(document.id)})
            if isinstance(exc, IngestionError):
                raise
            raise IngestionError(f"Ingestion failed: {exc}") from exc


def ingest_pdf(
    db: Session,
    *,
    pdf_path: str | Path,
    title: str,
    company: str,
    ticker: str | None,
    doc_type: DocumentType,
    fiscal_year: int,
    source_url: str | None = None,
    language: str = "en",
    allowed_roles: Sequence[str] | None = None,
    uploaded_by: User | None = None,
    metadata_extra: dict | None = None,
    reingest: bool = False,
    settings: Settings | None = None,
) -> Document:
    """Synchronous convenience wrapper used by scripts and tests."""
    cfg = settings or get_settings()
    document, should_process = register_document(
        db,
        pdf_path=pdf_path,
        title=title,
        company=company,
        ticker=ticker,
        doc_type=doc_type,
        fiscal_year=fiscal_year,
        source_url=source_url,
        language=language,
        allowed_roles=allowed_roles,
        uploaded_by=uploaded_by,
        metadata_extra=metadata_extra,
        settings=cfg,
    )
    if should_process or reingest:
        return process_document(db, document.id, settings=cfg, force=reingest)
    return document


def _build_chunks(
    parsed,  # type: ignore[no-untyped-def]
    cfg: Settings,
    *,
    company: str,
    title: str,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    counter = 0
    for page in parsed.pages:
        if page.text:
            page_chunks = chunk_text(
                page.text,
                page_number=page.number,
                start_index=counter,
                size=cfg.chunk_size,
                overlap=cfg.chunk_overlap,
                prefix=f"[{company} — {title} — page {page.number}]",
            )
            chunks.extend(page_chunks)
            counter += len(page_chunks)
        for table in page.tables:
            label = (
                f"[{company} — {title} — page {table.page_number} — table "
                f"{table.table_index + 1}] {table.caption or ''}".strip()
            )
            table_chunks = chunk_table_markdown(
                table.markdown,
                page_number=table.page_number,
                start_index=counter,
                table_label=label,
                table_key=(table.page_number, table.table_index),
            )
            chunks.extend(table_chunks)
            counter += len(table_chunks)
    return chunks
