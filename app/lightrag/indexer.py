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

from sqlalchemy import and_, or_, select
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
PageRange = tuple[int, int]


def normalise_keywords(keywords: Iterable[str] | None) -> tuple[str, ...]:
    """Case-insensitive, de-duplicated keywords in caller order."""
    seen: dict[str, None] = {}
    for keyword in keywords or ():
        cleaned = str(keyword).strip().lower()
        if cleaned:
            seen.setdefault(cleaned, None)
    return tuple(seen)


def normalise_page_ranges(page_ranges: Iterable[PageRange] | None) -> list[PageRange]:
    ranges: list[PageRange] = []
    for start, end in page_ranges or ():
        if start < 1 or end < start:
            raise ValueError(f"invalid page range {start}-{end}")
        ranges.append((int(start), int(end)))
    return ranges


def _sort_key(row: tuple[Chunk, Document]) -> tuple[object, ...]:
    chunk, document = row
    doc_type = getattr(document.doc_type, "value", document.doc_type)
    return (
        document.company,
        -document.fiscal_year,
        str(doc_type),
        chunk.page_number,
        chunk.chunk_index,
        str(chunk.id),
    )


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
    selected_pages: list[int] = field(default_factory=list)
    document_types: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    page_ranges: list[PageRange] = field(default_factory=list)


def _selection_stmt(
    *,
    companies: Iterable[str],
    doc_types: Iterable[DocumentType],
    public_only: bool,
    keywords: tuple[str, ...],
    page_range: PageRange | None,
    limit: int,
):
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
    if keywords:
        # Literal, case-insensitive substring match; escape SQL wildcards so a
        # keyword such as "100%" cannot widen the selection.
        stmt = stmt.where(
            or_(
                *[
                    Chunk.content.ilike(
                        f"%{_escape_like(keyword)}%", escape="\\"
                    )
                    for keyword in keywords
                ]
            )
        )
    if page_range is not None:
        start, end = page_range
        stmt = stmt.where(and_(Chunk.page_number >= start, Chunk.page_number <= end))
    return stmt.order_by(
        Document.company,
        Document.fiscal_year.desc(),
        Document.doc_type,
        Chunk.page_number,
        Chunk.chunk_index,
        Chunk.id,
    ).limit(limit)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def select_chunks(
    db: Session,
    *,
    companies: Iterable[str],
    doc_types: Iterable[DocumentType] = INDEX_DOC_TYPES,
    max_chunks: int,
    public_only: bool = True,
    keywords: Iterable[str] | None = None,
    page_ranges: Iterable[PageRange] | None = None,
) -> list[tuple[Chunk, Document]]:
    """Deterministically pick at most ``max_chunks`` ready, readable chunks.

    ``keywords`` is an OR filter on chunk text. Multiple ``page_ranges`` split
    the budget round-robin so one bounded index still covers every requested
    section (for example climate pages and later water/biodiversity pages).
    """
    if max_chunks < 1:
        return []
    normalised_keywords = normalise_keywords(keywords)
    ranges = normalise_page_ranges(page_ranges)
    selected_companies = tuple(companies)
    selected_types = tuple(doc_types)

    def fetch(page_range: PageRange | None, limit: int):
        return list(
            db.execute(
                _selection_stmt(
                    companies=selected_companies,
                    doc_types=selected_types,
                    public_only=public_only,
                    keywords=normalised_keywords,
                    page_range=page_range,
                    limit=limit,
                )
            ).all()
        )

    if len(ranges) <= 1:
        return fetch(ranges[0] if ranges else None, max_chunks)

    buckets = [fetch(page_range, max_chunks) for page_range in ranges]
    rows: list[tuple[Chunk, Document]] = []
    seen: set[str] = set()
    while len(rows) < max_chunks and any(buckets):
        progressed = False
        for bucket in buckets:
            while bucket and len(rows) < max_chunks:
                chunk, document = bucket.pop(0)
                chunk_id = str(chunk.id)
                if chunk_id in seen:
                    continue
                seen.add(chunk_id)
                rows.append((chunk, document))
                progressed = True
                break
        if not progressed:
            break
    rows.sort(key=_sort_key)
    return rows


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
    keywords: Iterable[str] | None = None,
    page_ranges: Iterable[PageRange] | None = None,
    insert_fn: InsertFn | None = None,
) -> IndexReport:
    settings = settings or get_settings()
    selected_companies = companies or list(settings.lightrag_companies)
    selected_types = tuple(doc_types) if doc_types else INDEX_DOC_TYPES
    normalised_keywords = normalise_keywords(keywords)
    normalised_ranges = normalise_page_ranges(page_ranges)
    budget = max_chunks or settings.lightrag_max_chunks
    if limit is not None:
        budget = min(budget, limit)

    rows = select_chunks(
        db,
        companies=selected_companies,
        doc_types=selected_types,
        max_chunks=budget,
        public_only=public_only,
        keywords=normalised_keywords,
        page_ranges=normalised_ranges,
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
        selected_pages=[entry.page_number for entry in plan.entries],
        document_types=sorted({entry.doc_type for entry in plan.entries}),
        keywords=list(normalised_keywords),
        page_ranges=normalised_ranges,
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
