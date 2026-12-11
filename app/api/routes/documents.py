import logging
import tempfile
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AppError, NotFoundError, PermissionDeniedError
from app.core.security import (
    can_access_document,
    get_current_user,
    require_admin,
    visibility_filter,
)
from app.db.models import Document, DocumentStatus, DocumentType, TableRecord, User, UserRole
from app.db.session import get_db, get_session_factory
from app.ingestion.service import process_document, register_document
from app.retrieval.service import page_text
from app.schemas.documents import (
    DocumentDetail,
    DocumentListOut,
    DocumentOut,
    PageOut,
    TableOut,
    UploadResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


def _process_in_background(document_id: UUID, settings: Settings) -> None:
    session = get_session_factory()()
    try:
        process_document(session, document_id, settings=settings)
    except Exception:
        logger.exception("background ingestion failed", extra={"document_id": str(document_id)})
    finally:
        session.close()


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=201,
    summary="Upload a PDF report (administrator only)",
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    title: str = Form(..., min_length=3, max_length=500),
    company: str = Form(..., min_length=1, max_length=255),
    doc_type: DocumentType = Form(...),
    fiscal_year: int = Form(..., ge=1990, le=2030),
    ticker: str | None = Form(default=None),
    source_url: str | None = Form(default=None),
    language: str = Form(default="en"),
    allowed_roles: str | None = Form(default=None),
    db: Session = Depends(get_db),
    user: User = Depends(require_admin),
    settings: Settings = Depends(get_settings),
) -> UploadResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise AppError("Only PDF uploads are accepted.", status_code=422)
    roles: list[str] | None = None
    if allowed_roles:
        requested = [r.strip() for r in allowed_roles.split(",") if r.strip()]
        invalid = [r for r in requested if r not in UserRole.all_values()]
        if invalid:
            raise AppError(f"Unknown roles: {invalid}", status_code=422)
        roles = requested

    upload_dir = Path(settings.data_dir) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=upload_dir, suffix=".pdf", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            total = 0
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > settings.max_upload_mb * 1024 * 1024:
                    raise AppError(
                        f"File exceeds the {settings.max_upload_mb} MB limit.", status_code=413
                    )
                tmp.write(chunk)
        document, should_process = register_document(
            db,
            pdf_path=tmp_path,
            title=title,
            company=company,
            ticker=ticker,
            doc_type=doc_type,
            fiscal_year=fiscal_year,
            source_url=source_url,
            language=language,
            allowed_roles=roles,
            uploaded_by=user,
            settings=settings,
        )
        if should_process:
            background_tasks.add_task(_process_in_background, document.id, settings)
            message = "Document uploaded; processing started in the background."
        else:
            message = "This document is already in the library."
        return UploadResponse(document=DocumentOut.model_validate(document), message=message)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@router.get("", response_model=DocumentListOut)
def list_documents(
    company: str | None = None,
    doc_type: DocumentType | None = None,
    fiscal_year: int | None = None,
    status: DocumentStatus | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> DocumentListOut:
    stmt = select(Document).where(visibility_filter(user.role))
    count_stmt = select(func.count(Document.id)).where(visibility_filter(user.role))
    if company:
        stmt = stmt.where(Document.company == company)
        count_stmt = count_stmt.where(Document.company == company)
    if doc_type:
        stmt = stmt.where(Document.doc_type == doc_type)
        count_stmt = count_stmt.where(Document.doc_type == doc_type)
    if fiscal_year:
        stmt = stmt.where(Document.fiscal_year == fiscal_year)
        count_stmt = count_stmt.where(Document.fiscal_year == fiscal_year)
    if status:
        stmt = stmt.where(Document.status == status)
        count_stmt = count_stmt.where(Document.status == status)
    stmt = stmt.order_by(Document.company, Document.fiscal_year.desc(), Document.doc_type).limit(limit).offset(offset)
    items = list(db.scalars(stmt).all())
    total = int(db.scalar(count_stmt) or 0)
    return DocumentListOut(items=[DocumentOut.model_validate(d) for d in items], total=total)


@router.get("/facets")
def document_facets(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict:
    rows = db.execute(
        select(Document.company, Document.fiscal_year, Document.doc_type, Document.id)
        .where(visibility_filter(user.role))
        .order_by(Document.company, Document.fiscal_year)
    ).all()
    companies: dict[str, dict] = {}
    for company, year, doc_type, _ in rows:
        entry = companies.setdefault(company, {"company": company, "years": set(), "doc_types": set()})
        entry["years"].add(year)
        entry["doc_types"].add(doc_type.value if hasattr(doc_type, "value") else str(doc_type))
    return {
        "companies": [
            {
                "company": c["company"],
                "years": sorted(c["years"]),
                "doc_types": sorted(c["doc_types"]),
            }
            for c in companies.values()
        ],
        "doc_types": [d.value for d in DocumentType],
    }


@router.get("/{document_id}", response_model=DocumentDetail)
def get_document(
    document_id: UUID,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> DocumentDetail:
    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError("Document not found.")
    if not can_access_document(user, document.allowed_roles):
        raise PermissionDeniedError("Your role cannot access this document.")
    detail = DocumentDetail.model_validate(document)
    detail.chunk_count = len(document.chunks)
    detail.table_count = len(document.tables)
    return detail


@router.get("/{document_id}/pages/{page_number}", response_model=PageOut)
def get_page(
    document_id: UUID,
    page_number: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> PageOut:
    document, text, tables = page_text(db, user, document_id, page_number)
    return PageOut(
        document_id=document.id,
        page_number=page_number,
        text=text,
        tables=tables,
    )


@router.get("/{document_id}/tables", response_model=list[TableOut])
def get_tables(
    document_id: UUID,
    page: int | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> list[TableOut]:
    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError("Document not found.")
    if not can_access_document(user, document.allowed_roles):
        raise PermissionDeniedError("Your role cannot access this document.")
    stmt = select(TableRecord).where(TableRecord.document_id == document_id)
    if page is not None:
        stmt = stmt.where(TableRecord.page_number == page)
    records = db.scalars(stmt.order_by(TableRecord.page_number, TableRecord.table_index)).all()
    return [
        TableOut(
            table_id=r.id,
            document_id=r.document_id,
            page_number=r.page_number,
            caption=r.caption,
            markdown=r.markdown,
            columns=r.columns_json,
            rows=r.rows_json,
        )
        for r in records
    ]


@router.get("/{document_id}/file")
def download_file(
    document_id: UUID,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError("Document not found.")
    if not can_access_document(user, document.allowed_roles):
        raise PermissionDeniedError("Your role cannot access this document.")
    path = Path(document.file_path)
    if not path.exists():
        raise NotFoundError("Stored PDF file is missing.")
    return FileResponse(path, media_type="application/pdf", filename=f"{document.title}.pdf")
