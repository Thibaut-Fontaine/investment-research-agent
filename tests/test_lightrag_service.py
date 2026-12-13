"""Contract tests for the optional LightRAG adapter.

No test in this module imports the ``lightrag`` package or calls an LLM, a
network endpoint or a real event loop thread.
"""

import builtins
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.db.models import DocumentType, UserRole
from app.lightrag.mapping import result_from_query_data
from app.lightrag.service import LightRAGService
from app.lightrag.source_map import SourceMap, build_file_path
from app.lightrag.visibility import enforce_visibility
from app.schemas.research import GraphQueryResult


def _settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "lightrag_enabled": True,
        "lightrag_dir": str(tmp_path),
        "lightrag_workspace": "test_ws",
    }
    values.update(overrides)
    return Settings(**values)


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
        content="Consolidated net sales reached EUR 44,551 million in 2024.",
    )


def _populate(tmp_path: Path, *pairs):
    source_map = SourceMap(embedding_model="sentence-transformers/all-MiniLM-L6-v2", embedding_dim=384)
    paths = []
    for document, chunk in pairs:
        path = build_file_path(document, chunk)
        source_map.add(
            path,
            chunk_id=chunk.id,
            document_id=document.id,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            document_title=document.title,
            company=document.company,
            fiscal_year=document.fiscal_year,
            doc_type=document.doc_type.value,
        )
        paths.append(path)
    index_dir = tmp_path / "test_ws"
    index_dir.mkdir(parents=True, exist_ok=True)
    source_map.save(index_dir / "source_map.json")
    return source_map, paths


def _query_data(path: str, entity_name: str = "Sanofi") -> dict:
    return {
        "status": "success",
        "message": "Query processed successfully",
        "data": {
            "entities": [
                {
                    "entity_name": entity_name,
                    "entity_type": "organization",
                    "description": f"{entity_name} is a global healthcare company.",
                    "source_id": "chunk-abc123",
                    "file_path": path,
                }
            ],
            "relationships": [
                {
                    "src_id": entity_name,
                    "tgt_id": "Regeneron",
                    "description": "Collaboration on immunology programmes.",
                    "keywords": "collaboration",
                    "source_id": "chunk-abc123",
                    "file_path": path,
                }
            ],
            "chunks": [
                {
                    "reference_id": "1",
                    "content": "Consolidated net sales reached EUR 44,551 million in 2024.",
                    "file_path": path,
                    "chunk_id": "chunk-abc123",
                }
            ],
            "references": [{"reference_id": "1", "file_path": path}],
        },
        "metadata": {"query_mode": "hybrid", "keywords": {"high_level": [], "low_level": []}},
    }


class _FakeDB:
    def __init__(self, documents) -> None:
        self._documents = {document.id: document for document in documents}

    def get(self, model, key):  # noqa: ANN001 - mimics Session.get
        return self._documents.get(key)


def _user(role: UserRole) -> SimpleNamespace:
    return SimpleNamespace(role=role)


def test_lightrag_settings_are_disabled_by_default(tmp_path):
    settings = Settings()
    assert settings.lightrag_enabled is False
    assert settings.lightrag_workspace == "investment_research"
    assert settings.lightrag_companies == ["Sanofi"]
    assert settings.lightrag_max_chunks == 250
    assert settings.lightrag_mode == "hybrid"
    assert settings.lightrag_gleaning == 0
    assert settings.lightrag_max_async == 2
    assert settings.lightrag_top_k == 10
    assert settings.lightrag_source_map_path == (
        Path(settings.lightrag_dir) / settings.lightrag_workspace / "source_map.json"
    )
    assert settings.lightrag_configured is False

    enabled = _settings(tmp_path)
    assert enabled.lightrag_configured is False  # no index yet
    anchor, _ = _populate(tmp_path, (_document(), _chunk(_document())))
    assert anchor.entries
    assert enabled.lightrag_configured is True


def test_disabled_service_returns_degraded_without_importing_lightrag(tmp_path, monkeypatch):
    settings = _settings(tmp_path, lightrag_enabled=False)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "lightrag" or name.startswith("lightrag."):
            raise AssertionError("lightrag must not be imported while disabled")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    service = LightRAGService(settings=settings, db=None, user=None)
    try:
        result = service.query("Sanofi net sales 2024", limit=5, mode="hybrid")
    finally:
        service.close()

    assert isinstance(result, GraphQueryResult)
    assert result.degraded is True
    assert "disabled" in (result.note or "").lower()
    assert result.sources == []


def test_enabled_service_without_index_degrades(tmp_path):
    settings = _settings(tmp_path)
    (tmp_path / "test_ws").mkdir()
    service = LightRAGService(
        settings=settings, db=_FakeDB([]), user=_user(UserRole.EQUITY_ANALYST)
    )
    try:
        result = service.query("Sanofi net sales 2024", limit=5, mode="hybrid")
    finally:
        service.close()

    assert result.degraded is True
    assert "index" in (result.note or "").lower()


def test_query_maps_file_paths_to_page_cited_sources(tmp_path):
    document = _document()
    chunk = _chunk(document)
    source_map, (path,) = _populate(tmp_path, (document, chunk))

    result = result_from_query_data("Sanofi net sales", "hybrid", _query_data(path), source_map)

    assert result.degraded is False
    assert len(result.sources) == 1
    source = result.sources[0]
    assert source.chunk_id == chunk.id
    assert source.document_id == document.id
    assert source.page_number == 42
    assert source.document_title == document.title
    assert source.company == "Sanofi"
    assert source.fiscal_year == 2024
    assert source.file_path == path
    assert "44,551" in source.excerpt
    assert [entity.name for entity in result.entities] == ["Sanofi"]
    assert result.relations[0].source == "Sanofi"
    assert result.relations[0].target == "Regeneron"
    assert "Sanofi" in result.context
    assert path in result.context


def test_mapping_ignores_unknown_paths_without_crashing(tmp_path):
    document = _document()
    chunk = _chunk(document)
    source_map, _ = _populate(tmp_path, (document, chunk))

    data = _query_data("sanofi/2024/annual_report/unknown.txt")
    result = result_from_query_data("Sanofi net sales", "hybrid", data, source_map)

    assert result.degraded is False
    assert result.sources == []
    assert result.unmapped_paths == ["sanofi/2024/annual_report/unknown.txt"]


def test_visibility_drops_restricted_sources_and_their_graph_text(tmp_path):
    public_document = _document()
    restricted_document = _document(title="BNP Paribas FY2024 (credit only)")
    public_chunk = _chunk(public_document)
    restricted_chunk = _chunk(restricted_document, page=7, index=1)
    source_map, (public_path, restricted_path) = _populate(
        tmp_path, (public_document, public_chunk), (restricted_document, restricted_chunk)
    )

    data = _query_data(public_path, entity_name="Sanofi")
    restricted = _query_data(restricted_path, entity_name="BNP Paribas")
    data["data"]["entities"].extend(restricted["data"]["entities"])
    data["data"]["relationships"].extend(restricted["data"]["relationships"])
    data["data"]["chunks"].extend(restricted["data"]["chunks"])
    combined = result_from_query_data("Sanofi and BNP", "hybrid", data, source_map)

    restricted_document.allowed_roles = ["credit_analyst"]
    public_document.allowed_roles = ["equity_analyst", "esg_analyst", "credit_analyst"]
    db = _FakeDB([public_document, restricted_document])

    filtered = enforce_visibility(combined, db, _user(UserRole.EQUITY_ANALYST))

    assert [source.document_id for source in filtered.sources] == [public_document.id]
    assert [entity.name for entity in filtered.entities] == ["Sanofi"]
    assert all(relation.source != "BNP Paribas" for relation in filtered.relations)
    assert filtered.dropped_source_count == 1
    assert "BNP Paribas" not in filtered.context
    assert filtered.dropped_source_count == 1
    assert "restricted" in (filtered.note or "").lower()


def test_visibility_denies_unknown_documents():
    document = _document()
    chunk = _chunk(document)
    source_map_entries = SourceMap(embedding_model="m", embedding_dim=384)
    path = build_file_path(document, chunk)
    source_map_entries.add(
        path,
        chunk_id=chunk.id,
        document_id=document.id,
        page_number=chunk.page_number,
        chunk_index=chunk.chunk_index,
        document_title=document.title,
        company=document.company,
        fiscal_year=document.fiscal_year,
        doc_type=document.doc_type.value,
    )
    result = result_from_query_data(
        "Sanofi", "hybrid", _query_data(path), source_map_entries
    )
    filtered = enforce_visibility(result, _FakeDB([]), _user(UserRole.ADMINISTRATOR))
    assert filtered.sources == []
    assert filtered.dropped_source_count == 1


def test_lightrag_query_failure_degrades_instead_of_raising(tmp_path, monkeypatch):
    document = _document()
    chunk = _chunk(document)
    _populate(tmp_path, (document, chunk))
    settings = _settings(tmp_path)

    def broken_engine(_settings):  # noqa: ANN001
        raise RuntimeError("storage unavailable")

    monkeypatch.setattr("app.lightrag.service.get_engine", broken_engine)
    service = LightRAGService(
        settings=settings,
        db=_FakeDB([document]),
        user=_user(UserRole.ADMINISTRATOR),
    )
    try:
        result = service.query("Sanofi net sales", limit=5, mode="hybrid")
    finally:
        service.close()

    assert result.degraded is True
    assert "storage unavailable" in (result.note or "")


class _FakeCompletions:
    """Stand-in for ``AsyncOpenAI.chat.completions`` that records the request."""

    def __init__(self, *, content: str, finish_reason: str) -> None:
        self.content = content
        self.finish_reason = finish_reason
        self.requests: list[dict] = []

    async def create(self, **kwargs):  # noqa: ANN003, ANN201
        self.requests.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=self.finish_reason,
                    message=SimpleNamespace(content=self.content),
                )
            ],
            usage=SimpleNamespace(
                completion_tokens_details=SimpleNamespace(reasoning_tokens=8192)
            ),
        )


class _FakeClient:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)


def test_llm_requests_enough_output_tokens_for_reasoning_models(tmp_path):
    """The adapter must budget output tokens for a reasoning model.

    Regression: a 2000-token cap was entirely consumed by reasoning on a real
    Sanofi 20-F chunk (finish_reason=length, empty content), so LightRAG
    silently indexed documents with an empty graph.
    """
    from app.lightrag import service as service_module

    completions = _FakeCompletions(content="entity<|#|>Sanofi<|#|>Organization", finish_reason="stop")
    engine = service_module.RagEngine(
        _settings(tmp_path, llm_api_key="test-key", llm_model="deepseek-flash")
    )
    engine._client = _FakeClient(completions)

    import asyncio

    text = asyncio.run(engine._llm("Extract entities", system_prompt="You are a specialist."))

    assert text.startswith("entity<|#|>Sanofi")
    request = completions.requests[0]
    assert request["max_tokens"] >= 16384
    assert request["temperature"] == 0.0
    assert request["messages"][0] == {
        "role": "system",
        "content": "You are a specialist.",
    }


def test_llm_raises_on_truncated_empty_completion(tmp_path):
    """An empty completion must fail loudly, never index an empty graph."""
    from app.lightrag import service as service_module

    completions = _FakeCompletions(content="", finish_reason="length")
    engine = service_module.RagEngine(
        _settings(tmp_path, llm_api_key="test-key", llm_model="deepseek-flash")
    )
    engine._client = _FakeClient(completions)

    import asyncio

    with pytest.raises(RuntimeError) as excinfo:
        asyncio.run(engine._llm("Extract entities"))

    message = str(excinfo.value)
    assert "empty completion" in message
    assert "finish_reason=length" in message


class _FakeFuture:
    def __init__(self, outcome):  # noqa: ANN001
        self.outcome = outcome
        self.cancelled = False

    def result(self, timeout=None):  # noqa: ANN001, ANN201
        if self.cancelled or isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    def cancel(self):
        self.cancelled = True
        return True


def test_engine_run_cancels_the_future_on_timeout(tmp_path, monkeypatch):
    """A timed-out query must not leave a pending coroutine on the loop."""
    from app.lightrag import service as service_module

    future = _FakeFuture(TimeoutError("query timed out"))
    monkeypatch.setattr(
        service_module.asyncio,
        "run_coroutine_threadsafe",
        lambda coro, loop: future,
    )
    engine = service_module.RagEngine(_settings(tmp_path))
    engine._loop = object()  # type: ignore[assignment]

    with pytest.raises(TimeoutError):
        engine.run(object(), timeout=1)

    assert future.cancelled is True


def test_query_timeout_degrades_with_a_clear_note(tmp_path, monkeypatch):
    document = _document()
    chunk = _chunk(document)
    _populate(tmp_path, (document, chunk))
    settings = _settings(tmp_path)
    settings.lightrag_query_timeout = 1.0

    class TimeoutEngine:
        rag = SimpleNamespace(aquery_data=lambda *_a, **_k: object())

        def run(self, coro, *, timeout=None):  # noqa: ANN001
            raise TimeoutError(f"LightRAG query timed out (timeout={timeout})")

        def close(self):  # noqa: ANN201
            pass

    monkeypatch.setattr(
        "app.lightrag.service.get_engine", lambda _settings: TimeoutEngine()
    )
    service = LightRAGService(
        settings=settings,
        db=_FakeDB([document]),
        user=_user(UserRole.ESG_ANALYST),
    )
    try:
        result = service.query("Sanofi climate targets", limit=5, mode="hybrid")
    finally:
        service.close()

    assert result.degraded is True
    assert "timed out" in (result.note or "").lower() or "timeout" in (
        result.note or ""
    ).lower()
    assert result.sources == []


def test_query_without_mapped_evidence_degrades(tmp_path, monkeypatch):
    """A graph answer with no page-cited chunk must not look trustworthy."""
    document = _document()
    chunk = _chunk(document)
    _populate(tmp_path, (document, chunk))
    settings = _settings(tmp_path)
    payload = _query_data("sanofi/2024/esg_report/missing_p099_c00.txt")

    class UnmappedEngine:
        rag = SimpleNamespace(aquery_data=lambda *_a, **_k: object())

        def run(self, coro, *, timeout=None):  # noqa: ANN001
            return payload

        def close(self):  # noqa: ANN201
            pass

    monkeypatch.setattr(
        "app.lightrag.service.get_engine", lambda _settings: UnmappedEngine()
    )
    service = LightRAGService(
        settings=settings,
        db=_FakeDB([document]),
        user=_user(UserRole.ESG_ANALYST),
    )
    try:
        result = service.query("Sanofi water withdrawal", limit=5, mode="hybrid")
    finally:
        service.close()

    assert result.degraded is True
    assert result.sources == []
    assert "evidence" in (result.note or "").lower()


def test_service_close_is_idempotent_with_an_initialized_engine(tmp_path):
    class CountingEngine:
        def __init__(self):  # noqa: ANN204
            self.closed = 0

        def close(self):  # noqa: ANN201
            self.closed += 1

    engine = CountingEngine()
    service = LightRAGService(settings=_settings(tmp_path))
    service._engine = engine  # type: ignore[assignment]

    service.close()
    service.close()

    assert engine.closed == 1
    assert service._engine is None


def test_service_close_detaches_an_engine_that_fails_to_close(tmp_path):
    class ExplodingEngine:
        def __init__(self):  # noqa: ANN204
            self.calls = 0

        def close(self):  # noqa: ANN201
            self.calls += 1
            raise RuntimeError("storage flush failed")

    engine = ExplodingEngine()
    service = LightRAGService(settings=_settings(tmp_path))
    service._engine = engine  # type: ignore[assignment]

    with pytest.raises(RuntimeError):
        service.close()
    # The adapter must still be detached, so a retry is a clean no-op.
    service.close()

    assert engine.calls == 1
    assert service._engine is None


def test_close_cancels_pending_engine_workers():
    """LightRAG worker tasks must be cancelled on the loop that owns them."""
    import asyncio

    from app.lightrag import service as service_module

    async def scenario():
        worker = asyncio.create_task(asyncio.sleep(60))
        await asyncio.sleep(0)
        await service_module.RagEngine._cancel_pending_tasks()
        assert worker.cancelled()

    asyncio.run(scenario())
