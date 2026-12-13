"""Contradiction LLM budget and degraded-path regressions.

The con02 benchmark question exhausted the old 2,600-token budget: the model
returned an empty completion three times (``finish_reason=length``) and the
verification agent silently fell back with no explanation. These tests pin the
larger budget, the retry with an even larger one, and the explicit degraded
note.
"""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.agents import nodes
from app.agents.llm import LLMError, LLMResult
from app.agents.nodes import _llm_contradictions, verify_node
from app.agents.planner import ResearchPlan
from app.db.models import DocumentType
from app.schemas.research import EvidenceItem


def _evidence(index: int, title: str) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=f"E{index}",
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title=title,
        company="Sanofi",
        doc_type=DocumentType.ESG_REPORT,
        fiscal_year=2023,
        page_number=50 + index,
        excerpt="Total Scope 1 and 2 market-based emissions were reported.",
    )


class _ScriptedLLM:
    configured = True
    model = "stub"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[int] = []

    def complete_json(
        self, *, system: str, user: str, max_tokens: int = 2000, temperature=None
    ) -> LLMResult:
        self.calls.append(max_tokens)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return LLMResult(data=response, raw_text="{}", model=self.model, latency_ms=0.0)


def _ctx(llm):
    evidence = [_evidence(1, "2023 CSR"), _evidence(2, "2024 Sustainability Statement")]
    return SimpleNamespace(
        evidence=evidence,
        llm=llm,
        by_id=lambda evidence_id: next(
            (item for item in evidence if item.evidence_id == evidence_id), None
        ),
    )


PLAN = ResearchPlan(company="Sanofi", intent="contradiction")


def test_contradiction_llm_uses_a_large_token_budget():
    assert nodes.CONTRADICTION_MAX_TOKENS >= 8192
    assert nodes.CONTRADICTION_RETRY_MAX_TOKENS > nodes.CONTRADICTION_MAX_TOKENS


def test_truncated_completion_is_retried_with_a_larger_budget():
    llm = _ScriptedLLM(
        [
            LLMError("LLM response did not contain a valid JSON object. (finish_reason=length)"),
            {"contradictions": []},
        ]
    )
    result = _llm_contradictions(_ctx(llm), PLAN, "Do the reports conflict?")
    assert result == []
    assert llm.calls == [nodes.CONTRADICTION_MAX_TOKENS, nodes.CONTRADICTION_RETRY_MAX_TOKENS]


def test_empty_json_completion_is_not_silently_accepted():
    """An empty ``{}`` payload is not a valid "no contradiction" answer."""
    llm = _ScriptedLLM([{}, {}])
    with pytest.raises(LLMError):
        _llm_contradictions(_ctx(llm), PLAN, "Do the reports conflict?")
    assert len(llm.calls) == 2


def test_verification_notes_the_degraded_contradiction_check(monkeypatch):
    from app.agents import nodes as nodes_module

    def boom(*args, **kwargs):
        raise LLMError("empty completion (finish_reason=length)")

    monkeypatch.setattr(nodes_module, "_llm_contradictions", boom)
    state = {
        "question": "Do the reports conflict?",
        "plan": PLAN,
        "facts": [],
        "candidates": {},
        "contradictions": [],
        "missing": [],
        "agents_run": [],
    }
    ctx = SimpleNamespace(llm=_ScriptedLLM([]), evidence=[], tool=None, db=None, user=None)
    result = verify_node(state, ctx)
    assert any("contradiction check" in note.lower() for note in result["missing"])
    assert any("deterministic" in note.lower() for note in result["missing"])


def test_no_llm_contradiction_check_when_disabled(monkeypatch):
    """The deterministic path stays authoritative when no LLM is configured."""
    from app.agents import nodes as nodes_module

    called = {"value": False}

    def boom(*args, **kwargs):
        called["value"] = True
        raise AssertionError("should not be called")

    monkeypatch.setattr(nodes_module, "_llm_contradictions", boom)
    state = {
        "question": "Do the reports conflict?",
        "plan": PLAN,
        "facts": [],
        "candidates": {},
        "contradictions": [],
        "missing": [],
        "agents_run": [],
    }
    ctx = SimpleNamespace(
        llm=SimpleNamespace(configured=False), evidence=[], tool=None, db=None, user=None
    )
    verify_node(state, ctx)
    assert called["value"] is False
