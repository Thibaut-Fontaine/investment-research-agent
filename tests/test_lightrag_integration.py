"""Optional real-adapter integration test (skipped by default).

Enabling this test requires the ``lightrag-hku==1.5.7`` package, a cached
``tiktoken`` BPE file (first use downloads it) and:

    LIGHTRAG_INTEGRATION=1 pytest tests/test_lightrag_integration.py

It uses deterministic hash embeddings and a fake extraction LLM, so no API key
and no network call to an LLM provider happens. It proves that the pinned API
surface (``ainsert`` ids/file_paths, ``aquery_data`` payload) still matches the
adapter's expectations.
"""

import os
from uuid import uuid4

import pytest

pytestmark = pytest.mark.slow

if os.environ.get("LIGHTRAG_INTEGRATION") != "1":
    pytest.skip(
        "real LightRAG adapter test is opt-in (set LIGHTRAG_INTEGRATION=1)",
        allow_module_level=True,
    )

pytest.importorskip("lightrag")

from app.core.config import Settings  # noqa: E402
from app.lightrag.mapping import result_from_query_data  # noqa: E402
from app.lightrag.service import RagEngine  # noqa: E402
from app.lightrag.source_map import SourceMap  # noqa: E402

EXTRACTION = (
    "entity<|#|>Sanofi<|#|>organization<|#|>Global healthcare company.<|#|>healthcare, pharma\n"
    "relation<|#|>Sanofi<|#|>Regeneron<|#|>collaboration<|#|>They collaborate on immunology.\n"
    "<|COMPLETE|>"
)


class FakeEngine(RagEngine):
    """Hash embeddings + deterministic extraction; no provider calls."""

    async def _llm(self, prompt, system_prompt=None, history_messages=None, **kwargs):
        return EXTRACTION


def test_real_adapter_maps_file_paths_back_to_pages(tmp_path):
    settings = Settings(
        lightrag_enabled=True,
        lightrag_dir=str(tmp_path),
        lightrag_workspace="it",
        embedding_backend="hash",
        embedding_model="hash-384",
        llm_api_key="not-used",
    )
    engine = FakeEngine(settings)
    engine.start()
    try:
        path = "sanofi/2024/annual_report/abc12345_p042_c03.txt"
        chunk_id = str(uuid4())
        stored = engine.insert_documents(
            [chunk_id],
            ["Sanofi consolidated net sales reached EUR 44,551 million in 2024."],
            [path],
        )
        assert stored == 1

        from lightrag import QueryParam

        payload = engine.run(
            engine.rag.aquery_data(
                "Sanofi net sales",
                QueryParam(
                    mode="naive",
                    top_k=5,
                    chunk_top_k=5,
                    hl_keywords=["Sanofi"],
                    ll_keywords=["Sanofi"],
                ),
            )
        )
        assert payload["status"] == "success"
        returned_paths = {chunk["file_path"] for chunk in payload["data"]["chunks"]}
        # LightRAG normalises document file paths to the basename.
        assert path.rsplit("/", 1)[-1] in returned_paths

        source_map = SourceMap(embedding_model="hash-384", embedding_dim=384)
        source_map.add(
            path,
            chunk_id=chunk_id,
            document_id=uuid4(),
            page_number=42,
            chunk_index=3,
            document_title="Sanofi URD 2024",
            company="Sanofi",
            fiscal_year=2024,
            doc_type="annual_report",
        )
        result = result_from_query_data("Sanofi net sales", "naive", payload, source_map)
        assert result.degraded is False
        assert result.sources and result.sources[0].page_number == 42
    finally:
        engine.close()
