"""Convert LightRAG's retrieval payload into page-cited graph results.

This module is deliberately free of any ``lightrag`` import: it works on the
plain ``aquery_data`` dictionary, which makes the citation join testable
offline.
"""

from typing import Any

from app.lightrag.source_map import SourceMap, SourceMapEntry
from app.schemas.research import GraphEntity, GraphQueryResult, GraphRelation, GraphSource

GRAPH_FIELD_SEP = "<SEP>"
UNKNOWN_SOURCE = "unknown_source"
EXCERPT_CHARS = 400


def _split_paths(value: str | None) -> list[str]:
    if not value:
        return []
    paths = [part.strip() for part in str(value).split(GRAPH_FIELD_SEP)]
    return [path for path in paths if path and path != UNKNOWN_SOURCE]


def _excerpt(content: str) -> str:
    return " ".join(content.split())[:EXCERPT_CHARS]


def _source_from_entry(entry: SourceMapEntry, file_path: str, content: str) -> GraphSource:
    return GraphSource(
        chunk_id=entry.chunk_id,
        document_id=entry.document_id,
        page_number=entry.page_number,
        document_title=entry.document_title,
        company=entry.company,
        fiscal_year=entry.fiscal_year,
        doc_type=entry.doc_type,  # type: ignore[arg-type]
        excerpt=_excerpt(content),
        file_path=file_path,
    )


def render_context(
    entities: list[GraphEntity],
    relations: list[GraphRelation],
    sources: list[GraphSource],
) -> str:
    """Deterministic, citation-first rendering of the surviving graph facts."""
    lines: list[str] = []
    if entities:
        lines.append("Entities:")
        for entity in entities:
            suffix = f" ({entity.entity_type})" if entity.entity_type else ""
            lines.append(f"- {entity.name}{suffix}: {_excerpt(entity.description)}")
    if relations:
        lines.append("Relations:")
        for relation in relations:
            lines.append(
                f"- {relation.source} -> {relation.target}: {_excerpt(relation.description)}"
            )
    if sources:
        lines.append("Passages:")
        for index, source in enumerate(sources, start=1):
            page = f" p.{source.page_number}" if source.page_number is not None else ""
            reference = source.file_path or f"chunk {source.chunk_id}"
            lines.append(f"[{index}] {source.document_title}{page} ({reference})")
            if source.excerpt:
                lines.append(source.excerpt)
    return "\n".join(lines)


def result_from_query_data(
    query: str,
    mode: str,
    payload: dict[str, Any],
    source_map: SourceMap,
) -> GraphQueryResult:
    """Map every LightRAG ``file_path`` back to a stored chunk and page."""
    data = payload.get("data") or {}
    sources: list[GraphSource] = []
    unmapped: list[str] = []
    seen_chunks: set[str] = set()

    for chunk in data.get("chunks") or []:
        file_path = chunk.get("file_path") or ""
        entry = source_map.get(file_path)
        if entry is None:
            if file_path and file_path != UNKNOWN_SOURCE and file_path not in unmapped:
                unmapped.append(file_path)
            continue
        if str(entry.chunk_id) in seen_chunks:
            continue
        seen_chunks.add(str(entry.chunk_id))
        sources.append(_source_from_entry(entry, file_path, str(chunk.get("content") or "")))

    entities: list[GraphEntity] = []
    for item in data.get("entities") or []:
        name = str(item.get("entity_name") or item.get("entity") or "").strip()
        if not name:
            continue
        entities.append(
            GraphEntity(
                name=name,
                entity_type=str(item.get("entity_type") or item.get("type") or "UNKNOWN"),
                description=str(item.get("description") or ""),
                source_paths=_split_paths(item.get("file_path")),
            )
        )

    relations: list[GraphRelation] = []
    for item in data.get("relationships") or []:
        source = str(item.get("src_id") or item.get("entity1") or "").strip()
        target = str(item.get("tgt_id") or item.get("entity2") or "").strip()
        if not source or not target:
            continue
        relations.append(
            GraphRelation(
                source=source,
                target=target,
                description=str(item.get("description") or ""),
                source_paths=_split_paths(item.get("file_path")),
            )
        )

    notes: list[str] = []
    if unmapped:
        notes.append(
            f"{len(unmapped)} graph reference(s) had no source-map entry and were ignored."
        )
    return GraphQueryResult(
        query=query,
        mode=mode,
        context=render_context(entities, relations, sources),
        entities=entities,
        relations=relations,
        sources=sources,
        unmapped_paths=unmapped,
        note=" ".join(notes) or None,
    )
