"""Contract tests for the bounded LightRAG indexer.

The indexer never touches a real database in this module: ``select_chunks`` is
monkeypatched, and ``insert_fn`` stands in for the LightRAG adapter so no LLM or
network call can happen.
"""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.db.models import DocumentType
from app.lightrag.indexer import (
    IndexIntegrityError,
    build_plan,
    run_index,
)
from app.lightrag.source_map import SourceMap


def _settings(tmp_path) -> Settings:
    return Settings(
        lightrag_enabled=True,
        lightrag_dir=str(tmp_path),
        lightrag_workspace="test_ws",
        lightrag_max_chunks=250,
        lightrag_companies=["Sanofi"],
    )


def _document(**overrides):
    values = {
        "id": uuid4(),
        "title": "Sanofi Universal Registration Document 2024",
        "company": "Sanofi",
        "fiscal_year": 2024,
        "doc_type": DocumentType.ANNUAL_REPORT,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _chunk(document, page=1, index=0, content=None):
    return SimpleNamespace(
        id=uuid4(),
        document_id=document.id,
        page_number=page,
        chunk_index=index,
        content=content or f"Sanofi annual report page {page} chunk {index}.",
    )


def _rows(*pairs):
    return list(pairs)


def test_build_plan_keeps_one_document_per_chunk_with_unique_paths():
    first = _document()
    second = _document(doc_type=DocumentType.ESG_REPORT)
    rows = _rows(
        (_chunk(first, page=42, index=3), first),
        (_chunk(first, page=43, index=0), first),
        (_chunk(second, page=42, index=3), second),
    )

    plan = build_plan(rows)

    assert len(plan.entries) == 3
    assert len(plan.ids) == len(set(plan.ids)) == 3
    assert len(plan.paths) == len(set(plan.paths)) == 3
    assert len({path.rsplit("/", 1)[-1] for path in plan.paths}) == 3
    assert plan.texts == [chunk.content for chunk, _ in rows]


def test_build_plan_rejects_duplicate_chunk_ids():
    document = _document()
    chunk = _chunk(document)
    with pytest.raises(IndexIntegrityError):
        build_plan(_rows((chunk, document), (chunk, document)))


def test_build_plan_detects_identical_text_collapse():
    document = _document()
    rows = _rows(
        (_chunk(document, page=1, content="Same boilerplate."), document),
        (_chunk(document, page=2, content="Same boilerplate."), document),
        (_chunk(document, page=3, content="Different sentence."), document),
    )

    plan = build_plan(rows)

    assert plan.expected_indexed_documents == 2
    assert plan.collapsed_documents == 1


def test_dry_run_is_bounded_and_writes_nothing(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    settings.lightrag_max_chunks = 2
    documents = [_document(fiscal_year=year) for year in (2024, 2023, 2022)]
    rows = [(_chunk(document), document) for document in documents]
    captured = {}

    def fake_select(db, **kwargs):  # noqa: ANN001
        captured.update(kwargs)
        return rows

    def forbidden_insert(*_args, **_kwargs):
        raise AssertionError("dry-run must not insert")

    monkeypatch.setattr("app.lightrag.indexer.select_chunks", fake_select)
    report = run_index(
        None,
        settings,
        dry_run=True,
        insert_fn=forbidden_insert,
    )

    assert captured["companies"] == ["Sanofi"]
    assert report.dry_run is True
    assert report.selected_chunks <= 2
    assert report.expected_documents <= 2
    assert report.estimated_llm_calls >= report.expected_documents
    assert report.estimated_cost_usd > 0
    assert not settings.lightrag_source_map_path.exists()
    assert not settings.lightrag_index_dir.exists()


def test_run_index_writes_source_map_and_asserts_counts(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    document = _document()
    rows = [(_chunk(document, page=42, index=3), document)]
    monkeypatch.setattr("app.lightrag.indexer.select_chunks", lambda *_a, **_k: rows)
    inserted = {}

    def fake_insert(ids, texts, paths):
        inserted["ids"] = ids
        inserted["paths"] = paths
        return len(ids)

    report = run_index(None, settings, insert_fn=fake_insert)

    assert inserted["ids"] == [str(rows[0][0].id)]
    assert inserted["paths"] == report.paths
    assert report.indexed_documents == 1
    source_map = SourceMap.load(settings.lightrag_source_map_path)
    assert len(source_map.entries) == 1
    entry = source_map.get(report.paths[0])
    assert entry is not None
    assert entry.page_number == 42
    assert entry.chunk_id == rows[0][0].id


def test_run_index_raises_when_documents_are_silently_dropped(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    document = _document()
    rows = [
        (_chunk(document, page=1, content="Unique alpha."), document),
        (_chunk(document, page=2, content="Unique beta."), document),
    ]
    monkeypatch.setattr("app.lightrag.indexer.select_chunks", lambda *_a, **_k: rows)

    def lossy_insert(ids, texts, paths):
        return len(ids) - 1

    with pytest.raises(IndexIntegrityError):
        run_index(None, settings, insert_fn=lossy_insert)
    assert not settings.lightrag_source_map_path.exists()


def test_reindex_clears_stale_workspace_before_writing(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    settings.lightrag_index_dir.mkdir(parents=True)
    stale = settings.lightrag_index_dir / "kv_store_full_docs.json"
    stale.write_text("{}")
    document = _document()
    rows = [(_chunk(document), document)]
    monkeypatch.setattr("app.lightrag.indexer.select_chunks", lambda *_a, **_k: rows)

    run_index(None, settings, reindex=True, insert_fn=lambda ids, texts, paths: len(ids))

    assert not stale.exists()
    assert settings.lightrag_source_map_path.exists()


def test_limit_argument_caps_selection(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    document = _document()
    rows = [(_chunk(document, page=page), document) for page in (1, 2, 3, 4)]
    monkeypatch.setattr("app.lightrag.indexer.select_chunks", lambda *_a, **_k: rows)

    report = run_index(
        None, settings, limit=2, insert_fn=lambda ids, texts, paths: len(ids)
    )

    assert report.selected_chunks == 2
    assert len(report.paths) == 2


def _filter_settings(tmp_path) -> Settings:
    return Settings(
        lightrag_enabled=False,
        lightrag_dir=str(tmp_path),
        lightrag_workspace="filters",
        lightrag_max_chunks=50,
        lightrag_companies=["Sanofi"],
    )


def test_run_index_forwards_normalised_selection_filters(tmp_path, monkeypatch):
    """Doc-type, keyword and page filters must reach the bounded SQL query."""
    settings = _filter_settings(tmp_path)
    captured = {}

    def fake_select(db, **kwargs):  # noqa: ANN001
        captured.update(kwargs)
        return []

    monkeypatch.setattr("app.lightrag.indexer.select_chunks", fake_select)
    run_index(
        None,
        settings,
        doc_types=[DocumentType.ESG_REPORT],
        keywords=[" Water ", "water", "Biodiversity"],
        page_ranges=[(26, 31), (42, 51)],
        dry_run=True,
    )

    assert captured["doc_types"] == (DocumentType.ESG_REPORT,)
    assert captured["keywords"] == ("water", "biodiversity")
    assert captured["page_ranges"] == [(26, 31), (42, 51)]
    assert captured["public_only"] is True


def test_run_index_rejects_invalid_page_range(tmp_path, monkeypatch):
    settings = _filter_settings(tmp_path)
    monkeypatch.setattr("app.lightrag.indexer.select_chunks", lambda *_a, **_k: [])

    with pytest.raises(ValueError):
        run_index(None, settings, page_ranges=[(51, 42)], dry_run=True)


# --- integration: selection must be deterministic, public-only and bounded ---

pytestmark_int = pytest.mark.integration


def _db_document(session, **overrides):
    from app.db.models import Document, DocumentStatus, UserRole

    values = {
        "title": "Sanofi 2024 Sustainability Statement",
        "company": "Sanofi",
        "doc_type": DocumentType.ESG_REPORT,
        "fiscal_year": 2024,
        "file_path": f"data/{uuid4().hex}.pdf",
        "file_hash": uuid4().hex,
        "page_count": 162,
        "status": DocumentStatus.READY,
        "allowed_roles": UserRole.all_values(),
    }
    values.update(overrides)
    document = Document(**values)
    session.add(document)
    session.flush()
    return document


def _db_chunk(session, document, page, index=0, content=None):
    from app.db.models import Chunk

    chunk = Chunk(
        document_id=document.id,
        page_number=page,
        chunk_index=index,
        content=content or f"Sanofi ESG chunk page {page} index {index}.",
    )
    session.add(chunk)
    session.flush()
    return chunk


@pytestmark_int
def test_select_chunks_filters_doc_type_keyword_and_page_range(db_session):
    from app.lightrag.indexer import select_chunks

    esg = _db_document(db_session)
    annual = _db_document(
        db_session,
        title="Sanofi URD 2024",
        doc_type=DocumentType.ANNUAL_REPORT,
    )
    water = _db_chunk(db_session, esg, page=44, content="Water withdrawal fell 12%.")
    _db_chunk(db_session, esg, page=45, content="Biodiversity action plan.")
    _db_chunk(db_session, esg, page=60, content="Water use outside the range.")
    _db_chunk(db_session, annual, page=44, content="Water use in the annual report.")

    rows = select_chunks(
        db_session,
        companies=["Sanofi"],
        doc_types=[DocumentType.ESG_REPORT],
        keywords=["water"],
        page_ranges=[(40, 50)],
        max_chunks=10,
    )

    assert [chunk.id for chunk, _ in rows] == [water.id]


@pytestmark_int
def test_select_chunks_is_public_only_and_deterministic(db_session):
    from app.lightrag.indexer import select_chunks

    public = _db_document(db_session)
    restricted = _db_document(
        db_session,
        title="Sanofi restricted ESG draft",
        allowed_roles=["credit_analyst"],
    )
    second = _db_document(
        db_session,
        title="Sanofi 2024 Sustainability Statement annex",
    )
    for page in (30, 26, 28):
        _db_chunk(db_session, public, page=page)
    _db_chunk(db_session, second, page=27)
    _db_chunk(db_session, restricted, page=26)

    first = select_chunks(db_session, companies=["Sanofi"], max_chunks=10)
    second_run = select_chunks(db_session, companies=["Sanofi"], max_chunks=10)

    assert [str(chunk.id) for chunk, _ in first] == [
        str(chunk.id) for chunk, _ in second_run
    ]
    assert restricted.id not in {document.id for _, document in first}
    assert [chunk.page_number for chunk, _ in first] == sorted(
        chunk.page_number for chunk, _ in first
    )
    assert len(first) == 4


@pytestmark_int
def test_select_chunks_spreads_budget_across_page_ranges(db_session):
    from app.lightrag.indexer import select_chunks

    document = _db_document(db_session)
    early = [_db_chunk(db_session, document, page=page) for page in (26, 27, 28)]
    late = [_db_chunk(db_session, document, page=page) for page in (42, 43, 44)]

    rows = select_chunks(
        db_session,
        companies=["Sanofi"],
        page_ranges=[(26, 30), (42, 46)],
        max_chunks=4,
    )

    selected = [chunk.id for chunk, _ in rows]
    assert len(selected) == 4
    assert selected[0] in {chunk.id for chunk in early}
    assert selected[2] in {chunk.id for chunk in late}
    # Final ordering stays global and deterministic, not round-robin order.
    assert [chunk.page_number for chunk, _ in rows] == [26, 27, 42, 43]
