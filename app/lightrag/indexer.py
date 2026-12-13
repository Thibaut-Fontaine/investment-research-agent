"""Bounded, resumable indexing of stored chunks into a LightRAG workspace.

One LightRAG document is created per existing PostgreSQL chunk: the chunk UUID
is the document id and the file path encodes document, page and chunk index.
``chunk_token_size`` is set above our chunk size in the adapter, so LightRAG
never re-splits a stored chunk and the citation join stays 1:1.
"""

import logging
import shutil
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import EMBEDDING_DIM, Settings, get_settings
from app.db.models import Chunk, Document, DocumentStatus, DocumentType, UserRole
from app.lightrag.source_map import SourceMap, build_file_path

logger = logging.getLogger(__name__)

INDEX_DOC_TYPES: tuple[DocumentType, ...] = (
    DocumentType.ANNUAL_REPORT,
    DocumentType.ESG_REPORT,
    DocumentType.PRESENTATION,
)
PUBLIC_ROLES = [
    UserRole.EQUITY_ANALYST.value,
    UserRole.ESG_ANALYST.value,
    UserRole.CREDIT_ANALYST.value,
]

# Conservative planning estimates (DeepSeek peak rates, see README): the
# extraction system prompt dominates and is identical for every chunk.
INPUT_TOKENS_PER_CHUNK = 2500
OUTPUT_TOKENS_PER_CHUNK = 900
INPUT_USD_PER_MILLION = 0.30
OUTPUT_USD_PER_MILLION = 1.20

InsertFn = Callable[[list[str], list[str], list[str]], int]


class IndexIntegrityError(RuntimeError):
    """Raised when the chunk -> document mapping stops being 1:1."""


@dataclass
class IndexEntry:
    file_path: str
    chunk_id: str
    document_id: str
    page_number: int
    chunk_index: int
    document_title: str
    company: str
    fiscal_year: int
    doc_type: str
    text: str


@dataclass
class IndexPlan:
    entries: list[IndexEntry] = field(default_factory=list)
    collapsed_documents: int = 0

    @property
    def ids(self) -> list[str]:
        return [entry.chunk_id for entry in self.entries]

    @property
    def paths(self) -> list[str]:
        return [entry.file_path for entry in self.entries]

    @property
    def texts(self) -> list[str]:
        return [entry.text for entry in self.entries]

    @property
    def expected_indexed_documents(self) -> int:
        return len(self.entries) - self.collapsed_documents


@dataclass
class IndexReport:
    companies: list[str]
    selected_chunks: int
    expected_documents: int
    collapsed_documents: int
    paths: list[str]
    source_map_path: str
    dry_run: bool
    estimated_llm_calls: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: float
    indexed_documents: int = 0
    source_map_entries: int = 0


def select_chunks(
    db: Session,
    *,
    companies: Iterable[str],
    doc_types: Iterable[DocumentType] = INDEX_DOC_TYPES,
    max_chunks: int,
    public_only: bool = True,
) -> list[tuple[Chunk, Document]]:
    """Deterministically pick at most ``max_chunks`` ready, readable chunks."""
    stmt = (
        select(Chunk, Document)
        .join(Document, Chunk.document_id == Document.id)
        .where(Document.status == DocumentStatus.READY)
        .where(Document.company.in_(list(companies)))
        .where(Document.doc_type.in_(list(doc_types)))
    )
    if public_only:
        # Restricted documents are never mixed into a shared graph workspace:
        # entity descriptions aggregate text and cannot be RBAC-filtered later.
        for role in PUBLIC_ROLES:
            stmt = stmt.where(Document.allowed_roles.contains([role]))
    stmt = stmt.order_by(
        Document.company,
        Document.fiscal_year.desc(),
        Document.doc_type,
        Chunk.page_number,
        Chunk.chunk_index,
    ).limit(max_chunks)
    return list(db.execute(stmt).all())


def build_plan(rows: Iterable[tuple[Chunk, Document]]) -> IndexPlan:
    plan = IndexPlan()
    seen_chunks: set[str] = set()
    seen_paths: set[str] = set()
    texts: Counter[str] = Counter()
    for chunk, document in rows:
        chunk_id = str(chunk.id)
        file_path = build_file_path(document, chunk)
        if chunk_id in seen_chunks:
            raise IndexIntegrityError(f"chunk {chunk_id} selected twice")
        if file_path in seen_paths:
            raise IndexIntegrityError(f"duplicate file path {file_path}")
        seen_chunks.add(chunk_id)
        seen_paths.add(file_path)
        texts[chunk.content] += 1
        plan.entries.append(
            IndexEntry(
                file_path=file_path,
                chunk_id=chunk_id,
                document_id=str(document.id),
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                document_title=document.title,
                company=document.company,
                fiscal_year=document.fiscal_year,
                doc_type=document.doc_type.value,
                text=chunk.content,
            )
        )
    # LightRAG dedups byte-identical chunks by content hash.
    plan.collapsed_documents = sum(count - 1 for count in texts.values() if count > 1)
    return plan


def _estimate(plan: IndexPlan, gleaning: int) -> tuple[int, int, int, float]:
    calls = plan.expected_indexed_documents * (1 + gleaning)
    input_tokens = plan.expected_indexed_documents * INPUT_TOKENS_PER_CHUNK
    output_tokens = plan.expected_indexed_documents * OUTPUT_TOKENS_PER_CHUNK
    cost = (
        input_tokens / 1_000_000 * INPUT_USD_PER_MILLION
        + output_tokens / 1_000_000 * OUTPUT_USD_PER_MILLION
    )
    return calls, input_tokens, output_tokens, round(cost, 4)


def _reset_workspace(settings: Settings) -> None:
    index_dir = settings.lightrag_index_dir.resolve()
    root = Path(settings.lightrag_dir).resolve()
    if index_dir == root or root not in index_dir.parents:
        raise IndexIntegrityError(f"refusing to delete {index_dir}")
    logger.warning("reindex: removing %s", index_dir)
    shutil.rmtree(index_dir, ignore_errors=True)


def run_index(
    db: Session | None,
    settings: Settings | None = None,
    *,
    companies: list[str] | None = None,
    doc_types: Iterable[DocumentType] | None = None,
    max_chunks: int | None = None,
    limit: int | None = None,
    reindex: bool = False,
    dry_run: bool = False,
    public_only: bool = True,
    insert_fn: InsertFn | None = None,
) -> IndexReport:
    settings = settings or get_settings()
    selected_companies = companies or list(settings.lightrag_companies)
    selected_types = tuple(doc_types) if doc_types else INDEX_DOC_TYPES
    budget = max_chunks or settings.lightrag_max_chunks
    if limit is not None:
        budget = min(budget, limit)

    rows = select_chunks(
        db,
        companies=selected_companies,
        doc_types=selected_types,
        max_chunks=budget,
        public_only=public_only,
    )
    rows = rows[:budget]
    plan = build_plan(rows)
    calls, input_tokens, output_tokens, cost = _estimate(plan, settings.lightrag_gleaning)
    report = IndexReport(
        companies=selected_companies,
        selected_chunks=len(rows),
        expected_documents=plan.expected_indexed_documents,
        collapsed_documents=plan.collapsed_documents,
        paths=plan.paths,
        source_map_path=str(settings.lightrag_source_map_path),
        dry_run=dry_run,
        estimated_llm_calls=calls,
        estimated_input_tokens=input_tokens,
        estimated_output_tokens=output_tokens,
        estimated_cost_usd=cost,
    )
    if dry_run or not plan.entries:
        return report

    if reindex:
        _reset_workspace(settings)
    settings.lightrag_index_dir.mkdir(parents=True, exist_ok=True)

    insert = insert_fn
    if insert is None:
        from app.lightrag.service import get_engine

        engine = get_engine(settings)
        insert = lambda ids, texts, paths: engine.insert_documents(ids, texts, paths)  # noqa: E731

    inserted = insert(plan.ids, plan.texts, plan.paths)
    if inserted < plan.expected_indexed_documents:
        raise IndexIntegrityError(
            f"LightRAG stored {inserted} document(s) but {plan.expected_indexed_documents} "
            "unique chunk(s) were submitted; the citation map would be lossy"
        )

    source_map = SourceMap(
        embedding_model=settings.embedding_model, embedding_dim=EMBEDDING_DIM
    )
    for entry in plan.entries:
        source_map.add(
            entry.file_path,
            chunk_id=entry.chunk_id,
            document_id=entry.document_id,
            page_number=entry.page_number,
            chunk_index=entry.chunk_index,
            document_title=entry.document_title,
            company=entry.company,
            fiscal_year=entry.fiscal_year,
            doc_type=entry.doc_type,
        )
    source_map.save(settings.lightrag_source_map_path)
    report.indexed_documents = inserted
    report.source_map_entries = len(source_map.entries)
    logger.info(
        "lightrag index written",
        extra={
            "chunks": len(plan.entries),
            "documents": inserted,
            "source_map": report.source_map_path,
        },
    )
    return report
