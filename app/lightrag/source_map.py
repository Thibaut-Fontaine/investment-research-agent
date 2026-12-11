"""Durable join between LightRAG documents and PostgreSQL chunks.

LightRAG only knows its own document ids and the ``file_path`` we pass to
``ainsert``. This sidecar records, for every file path, the exact page-cited
chunk it came from so query results can be turned back into evidence.

Two LightRAG behaviours drive the file-path shape:

* documents are deduplicated by *basename* (``normalize_document_file_path``),
  so the filename itself must be unique per chunk, not just the directory;
* identical chunk text is deduplicated by content hash, which is accounted for
  by the indexer (see ``IndexPlan.collapsed_documents``).
"""

import os
import re
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

SOURCE_MAP_VERSION = 1


class SourceMapError(RuntimeError):
    """Raised when a source map is corrupted, duplicated or incompatible."""


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-") or "unknown"


def build_file_path(document: Any, chunk: Any) -> str:
    """Unique LightRAG file path for one stored chunk.

    Example: ``sanofi/2024/annual_report/3f2a91bc_p042_c03.txt``. The short
    document id keeps basenames unique across report types and fiscal years.
    """
    doc_type = getattr(document.doc_type, "value", str(document.doc_type))
    return (
        f"{_slug(str(document.company))}/{document.fiscal_year}/{_slug(str(doc_type))}/"
        f"{document.id.hex[:8]}_p{chunk.page_number:03d}_c{chunk.chunk_index:02d}.txt"
    )


def _basename(path: str) -> str:
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


class SourceMapEntry(BaseModel):
    chunk_id: UUID
    document_id: UUID
    page_number: int
    chunk_index: int
    document_title: str
    company: str
    fiscal_year: int
    doc_type: str


class SourceMap(BaseModel):
    """Sidecar written atomically next to the LightRAG workspace files."""

    version: int = SOURCE_MAP_VERSION
    embedding_model: str
    embedding_dim: int
    entries: dict[str, SourceMapEntry] = Field(default_factory=dict)

    def add(self, file_path: str, **entry: Any) -> SourceMapEntry:
        if file_path in self.entries:
            raise SourceMapError(f"duplicate file path in source map: {file_path}")
        basename = _basename(file_path)
        if any(_basename(existing) == basename for existing in self.entries):
            # LightRAG normalises file paths to the basename, so a collision
            # here would silently merge two chunks.
            raise SourceMapError(f"duplicate basename in source map: {basename}")
        parsed = SourceMapEntry(**entry)
        if any(existing.chunk_id == parsed.chunk_id for existing in self.entries.values()):
            raise SourceMapError(f"chunk {parsed.chunk_id} already mapped")
        self.entries[file_path] = parsed
        return parsed

    def get(self, file_path: str | None) -> SourceMapEntry | None:
        if not file_path:
            return None
        entry = self.entries.get(file_path)
        if entry is not None:
            return entry
        # ``ainsert``/``aquery_data`` expose the canonical basename only, so
        # fall back to the (contractually unique) basename.
        basename = _basename(file_path)
        for stored_path, stored in self.entries.items():
            if _basename(stored_path) == basename:
                return stored
        return None

    def path_for_id(self, chunk_id: UUID | str) -> str | None:
        wanted = str(chunk_id)
        for file_path, entry in self.entries.items():
            if str(entry.chunk_id) == wanted:
                return file_path
        return None

    def ensure_embedding_compatible(self, model: str, dim: int) -> None:
        """1.5.7 has no embedding-baseline guard: fail loudly instead of
        querying an index built with different vectors."""
        if self.embedding_model != model or self.embedding_dim != dim:
            raise SourceMapError(
                "source map embedding baseline "
                f"{self.embedding_model}/{self.embedding_dim} does not match "
                f"{model}/{dim}; reindex the LightRAG workspace"
            )

    def save(self, path: str | Path) -> Path:
        """Write atomically: temp file in the same directory then os.replace."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump_json(indent=2)
        fd, temporary = tempfile.mkstemp(
            dir=target.parent, prefix="source_map-", suffix=".json.tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "SourceMap":
        source = Path(path)
        try:
            source_map = cls.model_validate_json(source.read_text(encoding="utf-8"))
        except OSError as exc:
            raise SourceMapError(f"cannot read source map {source}: {exc}") from exc
        if source_map.version != SOURCE_MAP_VERSION:
            raise SourceMapError(
                f"unsupported source map version {source_map.version} "
                f"(expected {SOURCE_MAP_VERSION})"
            )
        return source_map
