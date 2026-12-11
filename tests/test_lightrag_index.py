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
