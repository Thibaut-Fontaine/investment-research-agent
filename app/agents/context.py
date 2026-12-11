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

    def evidence_for(self, evidence_ids: list[str]) -> list[EvidenceItem]:
        wanted = set(evidence_ids)
        return [e for e in self.evidence if e.evidence_id in wanted]
