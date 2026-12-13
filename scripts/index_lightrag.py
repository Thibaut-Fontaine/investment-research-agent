#!/usr/bin/env python
"""Build the bounded, optional LightRAG knowledge-graph index.

Indexes at most ``LIGHTRAG_MAX_CHUNKS`` publicly readable chunks (default:
Sanofi annual/ESG/presentation reports) from PostgreSQL into a file-backed
LightRAG workspace and writes ``source_map.json`` next to it.

Examples::

    python scripts/index_lightrag.py --dry-run
    python scripts/index_lightrag.py --company Sanofi --limit 250
    python scripts/index_lightrag.py --reindex --limit 50

Indexing calls the configured OpenAI-compatible LLM once per chunk (extraction)
and is therefore neither free nor instant. Use ``--dry-run`` first.
"""

import argparse
import logging

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.models import DocumentType
from app.db.session import get_session_factory
from app.lightrag.indexer import PageRange, run_index
from app.lightrag.service import get_engine

logger = logging.getLogger(__name__)


def _page_range(value: str) -> PageRange:
    try:
        start_text, end_text = value.split("-", 1)
        start, end = int(start_text), int(end_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"page range must look like START-END, got {value!r}"
        ) from exc
    if start < 1 or end < start:
        raise argparse.ArgumentTypeError(f"invalid page range {value!r}")
    return (start, end)


def _split_keywords(values: list[str] | None) -> list[str]:
    keywords: list[str] = []
    for value in values or ():
        keywords.extend(part for part in value.split(",") if part.strip())
    return keywords


def _format_pages(pages: list[int]) -> str:
    if not pages:
        return "-"
    ordered = sorted(set(pages))
    spans: list[str] = []
    start = previous = ordered[0]
    for page in ordered[1:]:
        if page == previous + 1:
            previous = page
            continue
        spans.append(f"{start}-{previous}" if start != previous else str(start))
        start = previous = page
    spans.append(f"{start}-{previous}" if start != previous else str(start))
    return ",".join(spans)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--company",
        action="append",
        dest="companies",
        help="Company to index (repeatable; default: LIGHTRAG_COMPANIES).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum chunks to index (capped by LIGHTRAG_MAX_CHUNKS).",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        help="Override LIGHTRAG_MAX_CHUNKS for this run.",
    )
    parser.add_argument(
        "--doc-type",
        action="append",
        choices=[doc_type.value for doc_type in DocumentType],
        dest="doc_types",
        help="Document type to index (repeatable; default: annual/ESG/presentation).",
    )
    parser.add_argument(
        "--keyword",
        "--keywords",
        action="append",
        dest="keywords",
        help=(
            "Only chunks containing this case-insensitive keyword "
            "(repeatable or comma-separated)."
        ),
    )
    parser.add_argument(
        "--page-range",
        action="append",
        type=_page_range,
        dest="page_ranges",
        help=(
            "Only chunks in this inclusive page range, e.g. 26-31. Repeat to "
            "split the chunk budget evenly across several report sections."
        ),
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Delete the workspace and rebuild the index from scratch.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the selection, call and token estimate; write nothing.",
    )
    parser.add_argument(
        "--include-restricted",
        action="store_true",
        help=(
            "Also index documents restricted by role. Do not use in a shared "
            "workspace: entity text cannot be RBAC-filtered after extraction."
        ),
    )
    args = parser.parse_args()

    configure_logging()
    settings = get_settings()
    if not settings.lightrag_enabled and not args.dry_run:
        parser.error("LIGHTRAG_ENABLED is false; enable it or use --dry-run.")
    if not args.dry_run and not settings.llm_configured:
        parser.error("LLM_API_KEY is empty; LightRAG extraction needs an LLM.")
    if not args.dry_run and args.include_restricted:
        logger.warning(
            "indexing restricted documents into a shared workspace can leak "
            "their content through entity descriptions"
        )

    session = get_session_factory()()
    try:
        report = run_index(
            session,
            settings,
            companies=args.companies,
            doc_types=[DocumentType(value) for value in args.doc_types]
            if args.doc_types
            else None,
            max_chunks=args.max_chunks,
            limit=args.limit,
            reindex=args.reindex,
            dry_run=args.dry_run,
            public_only=not args.include_restricted,
            keywords=_split_keywords(args.keywords),
            page_ranges=args.page_ranges,
        )
    finally:
        session.close()

    print(
        f"companies={report.companies} chunks={report.selected_chunks} "
        f"expected_documents={report.expected_documents} "
        f"collapsed={report.collapsed_documents} dry_run={report.dry_run}"
    )
    print(
        f"doc_types={report.document_types} pages={_format_pages(report.selected_pages)} "
        f"keywords={report.keywords} page_ranges={report.page_ranges}"
    )
    print(
        f"estimated_calls={report.estimated_llm_calls} "
        f"input_tokens={report.estimated_input_tokens} "
        f"output_tokens={report.estimated_output_tokens} "
        f"cost_usd={report.estimated_cost_usd}"
    )
    if report.dry_run:
        print("dry-run: nothing written")
        return
    print(
        f"indexed_documents={report.indexed_documents} "
        f"source_map_entries={report.source_map_entries} "
        f"source_map={report.source_map_path}"
    )
    # Flush the file-backed storages before the process exits.
    get_engine(settings).close()


if __name__ == "__main__":
    main()
