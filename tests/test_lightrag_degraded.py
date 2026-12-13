"""Degraded-mode coverage: LightRAG must never crash or block the agents.

Every test here runs without the real package being usable, without an LLM and
without a network call.
"""

import builtins
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.db.models import DocumentType, UserRole
from app.lightrag.service import LightRAGService
from app.schemas.research import LightRAGQueryInput
from app.tools.service import ToolRunner


def _settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "lightrag_enabled": True,
        "lightrag_dir": str(tmp_path),
        "lightrag_workspace": "ws",
    }
    values.update(overrides)
    return Settings(**values)


def _write_source_map(tmp_path: Path, *, model: str | None = None) -> Path:
    from app.lightrag.source_map import SourceMap, build_file_path

    document = SimpleNamespace(
        id=uuid4(),
        title="Sanofi URD 2024",
        company="Sanofi",
        fiscal_year=2024,
        doc_type=DocumentType.ANNUAL_REPORT,
    )
    chunk = SimpleNamespace(
        id=uuid4(), page_number=42, chunk_index=3, content="Sanofi net sales."
    )
    source_map = SourceMap(
        embedding_model=model or Settings().embedding_model, embedding_dim=384
    )
    source_map.add(
        build_file_path(document, chunk),
        chunk_id=chunk.id,
        document_id=document.id,
        page_number=chunk.page_number,
        chunk_index=chunk.chunk_index,
        document_title=document.title,
        company=document.company,
        fiscal_year=document.fiscal_year,
        doc_type=document.doc_type.value,
    )
    return source_map.save(tmp_path / "ws" / "source_map.json")


def _identity() -> SimpleNamespace:
    return SimpleNamespace(role=UserRole.EQUITY_ANALYST)


def test_corrupted_source_map_degrades(tmp_path):
    _write_source_map(tmp_path)
    (tmp_path / "ws" / "source_map.json").write_text("{not valid json")
    service = LightRAGService(settings=_settings(tmp_path), db=object(), user=_identity())
    try:
        result = service.query("Sanofi net sales")
    finally:
        service.close()

    assert result.degraded is True
    assert "unusable" in (result.note or "")
    assert result.sources == []


def test_embedding_baseline_mismatch_degrades(tmp_path):
    _write_source_map(tmp_path, model="some-other-embedder")
    service = LightRAGService(settings=_settings(tmp_path), db=object(), user=_identity())
    try:
        result = service.query("Sanofi net sales")
    finally:
        service.close()

    assert result.degraded is True
    assert "baseline" in (result.note or "")


def test_missing_package_degrades_instead_of_raising(tmp_path, monkeypatch):
    _write_source_map(tmp_path)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "lightrag" or name.startswith("lightrag."):
            raise ImportError("No module named 'lightrag'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    service = LightRAGService(settings=_settings(tmp_path), db=object(), user=_identity())
    try:
        result = service.query("Sanofi net sales")
    finally:
        service.close()

    assert result.degraded is True
    assert "no module named" in (result.note or "").lower()
    assert "lightrag" in (result.note or "").lower()


def test_tool_default_factory_degrades_when_index_is_missing(tmp_path):
    runner = ToolRunner(
        None,
        _identity(),
        _settings(tmp_path),
    )

    output = runner.lightrag_query(LightRAGQueryInput(query="Sanofi net sales"))

    assert output.degraded is True
    assert "index" in (output.note or "").lower()
    assert output.sources == []
    assert runner.traces[-1].tool == "lightrag_query"


def test_close_is_idempotent_when_disabled(tmp_path):
    service = LightRAGService(settings=_settings(tmp_path, lightrag_enabled=False))
    service.close()
    service.close()
    result = service.query("Sanofi net sales")
    assert result.degraded is True


@pytest.mark.parametrize("mode", ["local", "global", "hybrid", "naive", "mix"])
def test_degraded_result_preserves_requested_mode(tmp_path, mode):
    service = LightRAGService(settings=_settings(tmp_path, lightrag_enabled=False))
    result = service.query("Sanofi net sales", mode=mode)
    assert result.mode == mode
    assert result.degraded is True


def test_disabled_path_never_imports_or_starts_lightrag_even_with_an_index(
    tmp_path, monkeypatch
):
    """Regression: the feature flag short-circuits before any heavy import.

    A stale index on disk must not make the disabled path touch ``lightrag``,
    open a workspace or start the engine thread.
    """
    _write_source_map(tmp_path)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "lightrag" or name.startswith("lightrag."):
            raise AssertionError("lightrag must not be imported while disabled")
        return real_import(name, *args, **kwargs)

    def forbidden_engine(_settings):  # noqa: ANN001
        raise AssertionError("the engine must not start while disabled")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr("app.lightrag.service.get_engine", forbidden_engine)
    service = LightRAGService(
        settings=_settings(tmp_path, lightrag_enabled=False),
        db=object(),
        user=_identity(),
    )
    try:
        result = service.query("Sanofi climate targets", limit=5, mode="hybrid")
    finally:
        service.close()

    assert result.degraded is True
    assert "disabled" in (result.note or "").lower()
    assert result.sources == []
    assert service._engine is None
