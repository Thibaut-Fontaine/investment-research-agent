"""Role-based filtering for knowledge-graph results.

Entity descriptions aggregate text across documents, so access control cannot
be applied to the rendered context string after the fact. The service therefore
indexes only publicly readable chunks and, as defence in depth, re-checks every
returned provenance path before exposing a result.
"""

import logging
from typing import Any
from uuid import UUID

from app.core.security import can_access_document
from app.lightrag.mapping import render_context
from app.schemas.research import GraphQueryResult

logger = logging.getLogger(__name__)


def _document_is_visible(
    db: Any,
    user: Any,
    document_id: UUID,
    cache: dict[UUID, bool],
) -> bool:
    if db is None or user is None:
        return False
    if document_id in cache:
        return cache[document_id]
    from app.db.models import Document

    document = db.get(Document, document_id)
    # Unknown documents are denied: a stale index must never widen access.
    allowed = document is not None and can_access_document(
        user, list(document.allowed_roles or [])
    )
    cache[document_id] = allowed
    return allowed


def filter_sources(db: Any, user: Any, sources: list[Any]) -> list[Any]:
    """Return only the sources whose document the user may read."""
    cache: dict[UUID, bool] = {}
    return [
        source
        for source in sources
        if _document_is_visible(db, user, source.document_id, cache)
    ]


def enforce_visibility(result: GraphQueryResult, db: Any, user: Any) -> GraphQueryResult:
    """Drop every source (and graph fact) the current user may not read."""
    visible_sources = filter_sources(db, user, result.sources)
    dropped_sources = len(result.sources) - len(visible_sources)
    visible_paths = {source.file_path for source in visible_sources if source.file_path}
    denied_paths = {
        source.file_path
        for source in result.sources
        if source.file_path and source.file_path not in visible_paths
    }

    def _keepers(source_paths: list[str]) -> bool:
        paths = [path for path in source_paths if path]
        if any(path in denied_paths for path in paths):
            return False
        if paths:
            return all(path in visible_paths for path in paths)
        # Unattributable text is only safe when nothing was restricted.
        return not denied_paths

    result.entities = [
        entity for entity in result.entities if _keepers(entity.source_paths)
    ]
    result.relations = [
        relation for relation in result.relations if _keepers(relation.source_paths)
    ]
    result.sources = visible_sources
    result.dropped_source_count = dropped_sources
    if denied_paths:
        note = (
            f"{len(denied_paths)} source(s) were withheld because they are restricted "
            "by role-based access control."
        )
        result.note = f"{result.note} {note}".strip() if result.note else note
        logger.info(
            "lightrag dropped restricted sources",
            extra={"dropped": len(denied_paths)},
        )
    result.context = render_context(result.entities, result.relations, result.sources)
    return result
