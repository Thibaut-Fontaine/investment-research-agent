"""Retriever protocol shared by the real adapter and test fakes."""

from typing import Protocol, runtime_checkable

from app.schemas.research import GraphQueryResult


@runtime_checkable
class GraphRetriever(Protocol):
    """Sync-facing graph retrieval backend used by the tool layer."""

    def query(
        self, query: str, limit: int = 5, mode: str = "hybrid"
    ) -> GraphQueryResult: ...
