from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.db.models import DocumentStatus, DocumentType, UserRole


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str
    name: str
    role: UserRole
    created_at: datetime


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    company: str
    ticker: str | None
    doc_type: DocumentType
    fiscal_year: int
    language: str
    source_url: str | None
    page_count: int
    status: DocumentStatus
    error: str | None
    allowed_roles: list[str]
    metadata_json: dict[str, Any]
    created_at: datetime
    processed_at: datetime | None


class DocumentDetail(DocumentOut):
    chunk_count: int = 0
    table_count: int = 0


class DocumentListOut(BaseModel):
    items: list[DocumentOut]
    total: int


class PageOut(BaseModel):
    document_id: UUID
    page_number: int
    text: str
    tables: list[dict[str, Any]] = Field(default_factory=list)


class TableOut(BaseModel):
    table_id: UUID
    document_id: UUID
    page_number: int
    caption: str | None
    markdown: str
    columns: list[Any]
    rows: list[Any]


class UploadResponse(BaseModel):
    document: DocumentOut
    message: str = "Document uploaded; processing started in the background."
