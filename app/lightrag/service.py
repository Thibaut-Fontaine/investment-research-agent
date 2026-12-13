"""Optional LightRAG adapter with a dedicated event-loop thread.

LightRAG storages bind themselves to the event loop that calls
``initialize_storages``; using ``asyncio.run`` per request would eventually
corrupt them. One process-wide engine per workspace therefore owns a single
loop thread, and every coroutine is submitted to it with a timeout.

The ``lightrag`` package is imported lazily and only when a query or an index is
actually requested, so the default install and the test suite never need it.
"""

import asyncio
import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import EMBEDDING_DIM, Settings, get_settings
from app.ingestion.embeddings import get_embedder
from app.lightrag.mapping import result_from_query_data
from app.lightrag.source_map import SourceMap, SourceMapError
from app.lightrag.visibility import enforce_visibility
from app.schemas.research import GraphQueryResult

logger = logging.getLogger(__name__)

CHUNK_TOKEN_SIZE = 3000  # larger than any 1200-character stored chunk
EMBEDDING_MAX_TOKENS = 512
ENGINE_START_TIMEOUT = 120.0
MAX_OUTPUT_TOKENS = 16384

_ENGINES: dict[tuple[str, str], "RagEngine"] = {}
_ENGINES_LOCK = threading.Lock()


def _engine_key(settings: Settings) -> tuple[str, str]:
    return (str(Path(settings.lightrag_dir).resolve()), settings.lightrag_workspace)


def get_engine(settings: Settings) -> "RagEngine":
    """Return (starting if needed) the process-wide engine for a workspace."""
    key = _engine_key(settings)
    with _ENGINES_LOCK:
        engine = _ENGINES.get(key)
        if engine is not None and engine.alive:
            return engine
        engine = RagEngine(settings)
        engine.start()
        _ENGINES[key] = engine
        return engine


def _drop_engine(engine: "RagEngine") -> None:
    with _ENGINES_LOCK:
        for key, cached in list(_ENGINES.items()):
            if cached is engine:
                del _ENGINES[key]


class RagEngine:
    """Owns one ``LightRAG`` instance and the loop thread its storages live on."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.rag: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._start_error: BaseException | None = None
        self._closed = False
        self._client: Any = None

    @property
    def alive(self) -> bool:
        return (
            not self._closed
            and self._thread is not None
            and self._thread.is_alive()
            and self._start_error is None
        )

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._thread_main,
            name=f"lightrag-{self.settings.lightrag_workspace}",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(ENGINE_START_TIMEOUT):
            raise RuntimeError("LightRAG engine did not start in time")
        if self._start_error is not None:
            raise RuntimeError(
                f"LightRAG initialisation failed: {self._start_error}"
            ) from self._start_error

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._initialize())
        except BaseException as exc:  # noqa: BLE001 - propagate to start()
            self._start_error = exc
            self._ready.set()
            loop.close()
            return
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                loop.close()

    async def _initialize(self) -> None:
        from lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc

        settings = self.settings

        # LightRAG builds its global config with ``dataclasses.asdict``, which
        # deep-copies every field. A *bound method* would drag the engine (and
        # its locks) into that deepcopy and fail; plain functions are atomic.
        async def llm_model_func(
            prompt: str,
            system_prompt: str | None = None,
            history_messages: list[dict[str, str]] | None = None,
            **kwargs: Any,
        ) -> str:
            return await self._llm(
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                **kwargs,
            )

        async def embedding_func(texts: list[str], **kwargs: Any) -> np.ndarray:
            return await self._embed_documents(texts, **kwargs)

        self.rag = LightRAG(
            working_dir=settings.lightrag_dir,
            workspace=settings.lightrag_workspace,
            llm_model_func=llm_model_func,
            llm_model_name=settings.llm_model,
            embedding_func=EmbeddingFunc(
                embedding_dim=EMBEDDING_DIM,
                func=embedding_func,
                max_token_size=EMBEDDING_MAX_TOKENS,
                model_name=settings.embedding_model,
            ),
            chunk_token_size=CHUNK_TOKEN_SIZE,
            chunk_overlap_token_size=0,
            entity_extract_max_gleaning=settings.lightrag_gleaning,
            entity_extract_max_records=40,
            entity_extract_max_entities=25,
            llm_model_max_async=settings.lightrag_max_async,
            max_parallel_insert=2,
            enable_llm_cache=True,
        )
        await self.rag.initialize_storages()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _drop_engine(self)
        loop = self._loop
        if loop is not None and loop.is_running():
            if self.rag is not None:
                try:
                    future = asyncio.run_coroutine_threadsafe(
                        self.rag.finalize_storages(), loop
                    )
                    future.result(timeout=30)
                except Exception:  # pragma: no cover - best-effort shutdown
                    logger.warning("LightRAG finalize_storages failed", exc_info=True)
            try:
                # LightRAG spawns long-lived worker/health-check tasks. Stop
                # them on the loop that owns them; otherwise CPython closes the
                # loop underneath pending tasks and logs "Event loop is closed".
                future = asyncio.run_coroutine_threadsafe(
                    self._cancel_pending_tasks(), loop
                )
                future.result(timeout=10)
            except Exception:  # pragma: no cover - best-effort shutdown
                logger.warning("LightRAG task drain failed", exc_info=True)
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=10)

    @staticmethod
    async def _cancel_pending_tasks() -> None:
        current = asyncio.current_task()
        pending = [task for task in asyncio.all_tasks() if task is not current]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def run(self, coro: Any, *, timeout: float | None = None) -> Any:
        if self._loop is None or self._start_error is not None:
            raise RuntimeError("LightRAG engine is not running")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout or self.settings.lightrag_query_timeout)
        except TimeoutError:
            # Do not leave a pending coroutine queued on the engine loop: a
            # stuck query would otherwise delay or corrupt every later query.
            future.cancel()
            raise

    # -- model functions ---------------------------------------------------
    async def _embed_documents(self, texts: list[str], **_kwargs: Any) -> np.ndarray:
        embedder = get_embedder(self.settings)
        vectors = await asyncio.to_thread(embedder.embed_documents, list(texts))
        return np.asarray(vectors, dtype=np.float32)

    async def _llm(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> str:
        if not self.settings.llm_configured:
            raise RuntimeError("LLM_API_KEY is not configured for LightRAG")
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self.settings.llm_base_url,
                api_key=self.settings.llm_api_key,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=self.settings.llm_max_retries,
            )
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for message in history_messages or []:
            messages.append({"role": message["role"], "content": message["content"]})
        messages.append({"role": "user", "content": prompt})
        request: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": MAX_OUTPUT_TOKENS,
        }
        if kwargs.get("response_format"):
            request["response_format"] = kwargs["response_format"]
        response = await self._client.chat.completions.create(**request)
        choice = response.choices[0]
        content = choice.message.content or ""
        if not content:
            # A reasoning model can spend the whole output budget on hidden
            # reasoning and return an empty completion (finish_reason=length).
            # LightRAG would then "index" a document with an empty graph and
            # log only a missing-delimiter warning, so fail loudly instead.
            usage = getattr(response, "usage", None)
            reasoning = getattr(
                getattr(usage, "completion_tokens_details", None),
                "reasoning_tokens",
                None,
            )
            raise RuntimeError(
                "LLM returned an empty completion "
                f"(finish_reason={getattr(choice, 'finish_reason', None)}, "
                f"reasoning_tokens={reasoning}, max_tokens={MAX_OUTPUT_TOKENS}); "
                "the model likely exhausted its output budget on reasoning. "
                "Raise MAX_OUTPUT_TOKENS or use a non-reasoning model."
            )
        if getattr(choice, "finish_reason", None) == "length":
            logger.warning(
                "LLM response hit the output token limit; graph extraction may be partial",
                extra={"max_tokens": MAX_OUTPUT_TOKENS},
            )
        return content

    # -- indexing ----------------------------------------------------------
    def insert_documents(self, ids: list[str], texts: list[str], paths: list[str]) -> int:
        if self.rag is None:
            raise RuntimeError("LightRAG engine is not initialised")
        self.run(
            self.rag.ainsert(texts, file_paths=paths, ids=ids),
            timeout=self.settings.lightrag_index_timeout,
        )
        statuses = self.run(
            self.rag.aget_docs_by_ids(list(ids)),
            timeout=self.settings.lightrag_query_timeout,
        )
        return sum(1 for doc_id in ids if doc_id in (statuses or {}))


class LightRAGService:
    """Sync-facing adapter used by the tool layer and the indexer CLI."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        db: Any = None,
        user: Any = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db
        self.user = user
        self._engine: RagEngine | None = None

    def _degraded(
        self, query: str, mode: str, note: str, started: float
    ) -> GraphQueryResult:
        return GraphQueryResult(
            query=query,
            mode=mode or "off",
            degraded=True,
            note=note,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    def _get_engine(self) -> RagEngine:
        if self._engine is None:
            self._engine = get_engine(self.settings)
        return self._engine

    def query(
        self, query: str, limit: int = 10, mode: str | None = None
    ) -> GraphQueryResult:
        started = time.perf_counter()
        settings = self.settings
        selected_mode = mode or settings.lightrag_mode
        if not settings.lightrag_enabled:
            return self._degraded(
                query,
                selected_mode,
                "LightRAG is disabled (LIGHTRAG_ENABLED=false).",
                started,
            )
        source_map_path = settings.lightrag_source_map_path
        if not source_map_path.is_file():
            return self._degraded(
                query,
                selected_mode,
                f"LightRAG index not found at {source_map_path}; "
                "run scripts/index_lightrag.py.",
                started,
            )
        if self.db is None or self.user is None:
            return self._degraded(
                query,
                selected_mode,
                "LightRAG query requires an authenticated user for RBAC filtering.",
                started,
            )
        try:
            source_map = SourceMap.load(source_map_path)
            source_map.ensure_embedding_compatible(
                settings.embedding_model, EMBEDDING_DIM
            )
        except (OSError, ValueError, SourceMapError) as exc:
            return self._degraded(
                query, selected_mode, f"LightRAG index is unusable: {exc}", started
            )
        try:
            from lightrag import QueryParam

            engine = self._get_engine()
            param = QueryParam(
                mode=selected_mode,
                top_k=limit,
                chunk_top_k=min(limit, settings.lightrag_chunk_top_k),
                max_total_tokens=settings.lightrag_max_context_tokens,
                only_need_context=True,
                enable_rerank=False,
            )
            payload = engine.run(engine.rag.aquery_data(query, param))
            if payload.get("status") != "success":
                raise RuntimeError(str(payload.get("message") or "unknown failure"))
        except Exception as exc:  # noqa: BLE001 - degraded mode must never crash
            logger.warning("lightrag query failed", exc_info=exc)
            return self._degraded(
                query, selected_mode, f"LightRAG query failed: {exc}", started
            )
        result = result_from_query_data(query, selected_mode, payload, source_map)
        result = enforce_visibility(result, self.db, self.user)
        if not result.sources:
            # Never present graph text as evidence unless at least one chunk
            # maps back to a stored page. Unknown paths are already listed in
            # ``unmapped_paths``; surface them instead of a silent success.
            result.degraded = True
            detail = (
                f" ({len(result.unmapped_paths)} unmapped path(s))"
                if result.unmapped_paths
                else ""
            )
            note = (result.note + " " if result.note else "") + (
                "LightRAG returned no page-cited evidence that maps to the "
                f"source map{detail}; the answer is not usable as an "
                "evidence-backed result."
            )
            result.note = note
        result.duration_ms = round((time.perf_counter() - started) * 1000, 2)
        return result

    def close(self) -> None:
        engine = self._engine
        self._engine = None
        if engine is not None:
            engine.close()
