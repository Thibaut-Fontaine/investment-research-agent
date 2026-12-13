from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy.orm import Session

from app.agents.llm import LLMClient
from app.agents.planner import CorpusContext
from app.core.config import Settings
from app.core.security import can_access_document
from app.db.models import Chunk, Document, User
from app.schemas.research import EvidenceItem, SearchFilters
from app.tools.service import ToolRunner


@dataclass
class ResearchContext:
    db: Session
    user: User
    settings: Settings
    llm: LLMClient
    corpus: CorpusContext
    tool: ToolRunner
    request_filters: SearchFilters | None = None
    evidence: list[EvidenceItem] = field(default_factory=list)
    _by_chunk: dict[UUID, EvidenceItem] = field(default_factory=dict)
    # Evidence ids contributed by the optional knowledge-graph layer. They are
    # ordinary page-cited evidence items; the ids are tracked only so reporting
    # can cite them and explain where they came from.
    graph_evidence_ids: set[str] = field(default_factory=set)
    used_llm: bool = False
    llm_calls: int = 0

    def add_evidence(self, item: EvidenceItem, *, dedupe: bool = True) -> EvidenceItem:
        existing = self._by_chunk.get(item.chunk_id)
        if existing is not None and dedupe:
            return existing
        item = item.model_copy(update={"evidence_id": f"E{len(self.evidence) + 1}"})
        self.evidence.append(item)
        self._by_chunk.setdefault(item.chunk_id, item)
        return item

    def add_evidence_for_chunk(
        self,
        chunk_id: UUID,
        *,
        page_number: int,
        excerpt: str | None = None,
    ) -> EvidenceItem | None:
        existing = self._by_chunk.get(chunk_id)
        if existing is not None:
            return existing
        chunk = self.db.get(Chunk, chunk_id)
        if chunk is None:
            return None
        document = self.db.get(Document, chunk.document_id)
        if document is None or not can_access_document(self.user, document.allowed_roles):
            return None
        return self.add_evidence(
            EvidenceItem(
                chunk_id=chunk.id,
                document_id=document.id,
                document_title=document.title,
                company=document.company,
                doc_type=document.doc_type,
                fiscal_year=document.fiscal_year,
                page_number=page_number or chunk.page_number,
                kind=chunk.kind,
                excerpt=(excerpt or chunk.content)[:2400],
                source_url=document.source_url,
            )
        )

    def by_id(self, evidence_id: str) -> EvidenceItem | None:
        for item in self.evidence:
            if item.evidence_id == evidence_id:
                return item
        return None

    def has_chunk(self, chunk_id: UUID) -> bool:
        return chunk_id in self._by_chunk

    def has_page_excerpt(self, document_id: UUID, page_number: int, excerpt: str) -> bool:
        """True when the same passage is already stored for this page.

        Graph retrieval can return a different chunk id for a passage that
        normal retrieval already cited, so page-level deduplication needs the
        excerpt, not just the primary key.
        """
        needle = " ".join(excerpt.split())[:200]
        if not needle:
            return False
        return any(
            item.document_id == document_id
            and item.page_number == page_number
            and " ".join(item.excerpt.split())[:200] == needle
            for item in self.evidence
        )

    def evidence_for(self, evidence_ids: list[str]) -> list[EvidenceItem]:
        wanted = set(evidence_ids)
        return [e for e in self.evidence if e.evidence_id in wanted]
