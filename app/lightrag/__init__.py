"""Optional LightRAG knowledge-graph adapter (disabled by default)."""

from app.lightrag.base import GraphRetriever
from app.lightrag.service import LightRAGService, get_engine
from app.lightrag.source_map import SourceMap, SourceMapEntry, build_file_path

__all__ = [
    "GraphRetriever",
    "LightRAGService",
    "SourceMap",
    "SourceMapEntry",
    "build_file_path",
    "get_engine",
]
