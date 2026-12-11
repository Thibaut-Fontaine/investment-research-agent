"""Contract tests for the LightRAG chunk source map.

The source map is the only durable join between LightRAG documents and the
page-cited chunks stored in PostgreSQL, so its shape, uniqueness guarantees and
embedding baseline are treated as a contract.
"""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.db.models import DocumentType
from app.lightrag.source_map import SourceMap, SourceMapError, build_file_path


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


def _chunk(document, page=42, index=3):
    return SimpleNamespace(
        id=uuid4(),
        document_id=document.id,
        page_number=page,
        chunk_index=index,
        content="Consolidated net sales reached EUR 44,551 million.",
    )


def _entry(document, chunk):
    return {
        "chunk_id": chunk.id,
        "document_id": document.id,
        "page_number": chunk.page_number,
        "chunk_index": chunk.chunk_index,
        "document_title": document.title,
        "company": document.company,
        "fiscal_year": document.fiscal_year,
        "doc_type": document.doc_type.value,
    }


def test_source_map_roundtrip(tmp_path):
    document = _document()
    chunk = _chunk(document)
    path = build_file_path(document, chunk)

    source_map = SourceMap(embedding_model="all-MiniLM-L6-v2", embedding_dim=384)
    source_map.add(path, **_entry(document, chunk))
    source_map.save(tmp_path / "source_map.json")

    loaded = SourceMap.load(tmp_path / "source_map.json")
    entry = loaded.get(path)

    assert entry is not None
    assert entry.chunk_id == chunk.id
    assert entry.document_id == document.id
    assert entry.page_number == 42
    assert entry.chunk_index == 3
    assert entry.document_title == document.title
    assert entry.company == "Sanofi"
    assert entry.fiscal_year == 2024
    assert entry.doc_type == "annual_report"
    assert loaded.path_for_id(chunk.id) == path
    assert loaded.embedding_model == "all-MiniLM-L6-v2"
    assert loaded.embedding_dim == 384


def test_source_map_file_paths_are_unique_per_chunk():
    first_document = _document()
    second_document = _document(doc_type=DocumentType.ESG_REPORT)
    first_chunk = _chunk(first_document, page=42, index=3)
    second_chunk = _chunk(second_document, page=42, index=3)

    first_path = build_file_path(first_document, first_chunk)
    second_path = build_file_path(second_document, second_chunk)

    assert first_path != second_path
    # LightRAG dedups documents by basename, so the filename itself must carry
    # document identity, not only the directory.
    assert first_path.rsplit("/", 1)[-1] != second_path.rsplit("/", 1)[-1]
    assert "p042" in first_path
    assert "c03" in first_path
    assert first_path.startswith("sanofi/2024/")


def test_source_map_rejects_duplicate_file_path():
    document = _document()
    chunk = _chunk(document)
    path = build_file_path(document, chunk)
    source_map = SourceMap(embedding_model="all-MiniLM-L6-v2", embedding_dim=384)
    source_map.add(path, **_entry(document, chunk))

    with pytest.raises(SourceMapError):
        source_map.add(path, **_entry(document, _chunk(document)))


def test_source_map_resolves_lightrag_normalized_basename():
    document = _document()
    chunk = _chunk(document)
    path = build_file_path(document, chunk)
    source_map = SourceMap(embedding_model="all-MiniLM-L6-v2", embedding_dim=384)
    source_map.add(path, **_entry(document, chunk))

    # LightRAG stores and returns ``normalize_document_file_path``'s basename.
    entry = source_map.get(path.rsplit("/", 1)[-1])
    assert entry is not None and entry.chunk_id == chunk.id


def test_source_map_rejects_duplicate_basenames():
    document = _document()
    chunk = _chunk(document)
    source_map = SourceMap(embedding_model="all-MiniLM-L6-v2", embedding_dim=384)
    basename = build_file_path(document, chunk).rsplit("/", 1)[-1]
    source_map.add(f"sanofi/2024/{basename}", **_entry(document, chunk))

    with pytest.raises(SourceMapError):
        source_map.add(f"sanofi/2023/{basename}", **_entry(document, _chunk(document)))


def test_source_map_save_is_atomic(tmp_path):
    document = _document()
    chunk = _chunk(document)
    path = build_file_path(document, chunk)
    source_map = SourceMap(embedding_model="all-MiniLM-L6-v2", embedding_dim=384)
    source_map.add(path, **_entry(document, chunk))

    target = tmp_path / "nested" / "source_map.json"
    source_map.save(target)

    assert target.exists()
    assert not list(target.parent.glob("*.tmp"))
    payload = json.loads(target.read_text())
    assert payload["entries"][path]["chunk_id"] == str(chunk.id)


def test_source_map_refuses_mismatched_embedding_baseline(tmp_path):
    document = _document()
    chunk = _chunk(document)
    source_map = SourceMap(embedding_model="all-MiniLM-L6-v2", embedding_dim=384)
    source_map.add(build_file_path(document, chunk), **_entry(document, chunk))
    source_map.save(tmp_path / "source_map.json")

    loaded = SourceMap.load(tmp_path / "source_map.json")
    loaded.ensure_embedding_compatible("all-MiniLM-L6-v2", 384)
    with pytest.raises(SourceMapError):
        loaded.ensure_embedding_compatible("bge-small-en-v1.5", 384)
    with pytest.raises(SourceMapError):
        loaded.ensure_embedding_compatible("all-MiniLM-L6-v2", 768)


def test_source_map_baseline_survives_rerun(tmp_path):
    document = _document()
    chunk = _chunk(document)
    path = build_file_path(document, chunk)
    source_map = SourceMap(embedding_model="all-MiniLM-L6-v2", embedding_dim=384)
    source_map.add(path, **_entry(document, chunk))
    source_map.save(tmp_path / "source_map.json")

    assert len(SourceMap.load(tmp_path / "source_map.json").entries) == 1
