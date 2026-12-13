import hashlib
import json
import logging
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.agents.llm import LLMClient, get_llm
from app.core.config import Settings, get_settings
from app.core.security import can_access_document
from app.db.models import (
    Document,
    EvaluationResult,
    EvaluationRun,
    FinancialFact,
    User,
    UserRole,
)
from app.retrieval.service import search_documents
from app.schemas.evaluation import (
    EvalDataset,
    EvalQuestion,
    EvaluationMetrics,
    EvaluationReport,
    QuestionResult,
)
from app.schemas.research import SearchDocumentsInput, SearchFilters
from app.services.research_service import ask_question
from app.tools.financial import extract_numbers, numbers_match
from app.tools.service import ToolRunner

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "eval" / "dataset.json"
REPORTS_DIR = ROOT / "reports"


def load_dataset(path: str | Path | None = None) -> tuple[EvalDataset, str]:
    dataset_path = Path(path) if path else DEFAULT_DATASET
    raw = dataset_path.read_bytes()
    dataset = EvalDataset.model_validate(json.loads(raw))
    return dataset, hashlib.sha256(raw).hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def create_run(
    db: Session,
    dataset_hash: str,
    settings: Settings,
    llm: LLMClient,
    *,
    keep_facts: bool = False,
) -> EvaluationRun:
    """Create an evaluation run, clearing the derived fact cache first.

    ``financial_facts`` is a cache of rows derived by earlier runs; a fresh run
    must not inherit stale or mistyped values (an 18.8% tax rate stored as net
    income would be reused as if reported). ``keep_facts=True`` is the explicit
    opt-out. Normal research requests never call this function, so derived
    facts survive ordinary questions.
    """
    if not keep_facts:
        reset_derived_facts(db)
    run = EvaluationRun(
        status="running",
        dataset_hash=dataset_hash,
        model=llm.model if llm.configured else "deterministic-fallback",
        git_commit=git_commit(),
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def execute_run(
    db: Session,
    run: EvaluationRun,
    dataset: EvalDataset,
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    judge: bool = False,
    limit: int | None = None,
    top_k: int | None = None,
) -> EvaluationRun:
    cfg = settings or get_settings()
    client = llm or get_llm(cfg)
    k = top_k or cfg.evaluation_top_k
    users = {u.role: u for u in db.scalars(select(User)).all()}
    admin = users.get(UserRole.ADMINISTRATOR)
    if admin is None:
        raise RuntimeError("No administrator user found. Run scripts/seed_users.py first.")
    all_roles = set(UserRole.all_values())
    restricted = {
        d.title: d
        for d in db.scalars(select(Document)).all()
        if set(d.allowed_roles or []) != all_roles
    }
    questions = dataset.questions[:limit] if limit else dataset.questions
    started = time.perf_counter()
    results: list[QuestionResult] = []
    try:
        for index, question in enumerate(questions, start=1):
            q_started = time.perf_counter()
            result = evaluate_question(
                db,
                question,
                users=users,
                admin=admin,
                restricted=restricted,
                settings=cfg,
                llm=client,
                top_k=k,
                judge=judge,
            )
            result.metrics["latency_ms"] = round((time.perf_counter() - q_started) * 1000, 2)
            results.append(result)
            db.add(
                EvaluationResult(
                    run_id=run.id,
                    question_id=question.id,
                    passed=result.passed,
                    metrics=result.metrics,
                    details={
                        **result.details,
                        "question": question.question,
                        "category": question.category,
                        "failures": result.failures,
                    },
                )
            )
            db.commit()
            logger.info(
                "evaluation question done",
                extra={
                    "run_id": str(run.id),
                    "question_id": question.id,
                    "passed": result.passed,
                    "index": index,
                    "total": len(questions),
                },
            )
        metrics = aggregate_metrics(results)
        run.metrics = metrics.model_dump()
        run.status = "completed"
        run.finished_at = datetime.now(timezone.utc)
        report_path = _write_report(run, dataset, results, metrics)
        run.report_path = str(report_path)
        db.commit()
        db.refresh(run)
        logger.info(
            "evaluation completed",
            extra={
                "run_id": str(run.id),
                "pass_rate": metrics.pass_rate,
                "duration_s": round(time.perf_counter() - started, 1),
            },
        )
        return run
    except Exception as exc:
        db.rollback()
        run = db.get(EvaluationRun, run.id)
        if run is not None:
            run.status = "failed"
            run.error = str(exc)[:2000]
            run.finished_at = datetime.now(timezone.utc)
            db.commit()
        logger.exception("evaluation failed", extra={"run_id": str(run.id) if run else None})
        raise


def evaluate_question(
    db: Session,
    question: EvalQuestion,
    *,
    users: dict[UserRole, User],
    admin: User,
    restricted: dict[str, Document],
    settings: Settings,
    llm: LLMClient,
    top_k: int,
    judge: bool,
) -> QuestionResult:
    role = UserRole(question.user_role) if question.user_role in UserRole.all_values() else UserRole.EQUITY_ANALYST
    user = users.get(role, admin)
    metrics: dict[str, float | bool | None] = {}
    failures: list[str] = []
    details: dict[str, Any] = {"role": role.value}

    if question.category == "permission":
        allowed, detail = _evaluate_permission(db, question, user, restricted)
        metrics["permission_enforcement"] = allowed
        details["permission"] = detail
        if not allowed:
            failures.append("permission was not enforced")
        return QuestionResult(
            question_id=question.id,
            question=question.question,
            category=question.category,
            passed=not failures,
            metrics=metrics,
            failures=failures,
            details=details,
        )

    retrieval_query = question.retrieval_query or question.question
    filters = SearchFilters(**question.filters)
    if question.company and not (filters.company or filters.companies):
        filters = filters.model_copy(update={"company": question.company})
    try:
        retrieval = search_documents(
            db,
            user,
            SearchDocumentsInput(query=retrieval_query, filters=filters, limit=top_k),
            settings,
        )
        recall, precision = _retrieval_scores(question, retrieval.results)
        metrics["recall_at_k"] = recall
        metrics["precision_at_k"] = precision
        details["retrieved"] = [
            {"document": r.document_title, "page": r.page_number} for r in retrieval.results
        ]
        if recall is not None and recall < 0.5:
            failures.append(f"retrieval recall@{top_k}={recall:.2f}")
    except Exception as exc:
        metrics["recall_at_k"] = None
        metrics["precision_at_k"] = None
        failures.append(f"retrieval error: {exc}")

    answer = None
    try:
        query = ask_question(db, user, question.question, filters=filters, settings=settings, llm=llm)
        if query.answer is not None:
            from app.schemas.research import ResearchAnswer

            answer = ResearchAnswer.model_validate(query.answer)
        if answer is None:
            failures.append("no answer produced")
            return QuestionResult(
                question_id=question.id,
                question=question.question,
                category=question.category,
                passed=False,
                metrics=metrics,
                failures=failures,
                details=details,
            )
    except Exception as exc:
        failures.append(f"research error: {exc}")
        return QuestionResult(
            question_id=question.id,
            question=question.question,
            category=question.category,
            passed=False,
            metrics=metrics,
            failures=failures,
            details=details,
        )

    details["answer"] = {
        "headline": answer.headline,
        "summary": answer.summary[:1200],
        "refusal": answer.refusal,
        "intent": answer.routing.intent,
        "agents": answer.routing.agents_run,
        "tools": [t.tool for t in answer.routing.tool_calls],
    }

    accuracy = _answer_accuracy(question, answer)
    metrics["answer_accuracy"] = accuracy
    if question.expected_numbers and accuracy < 1.0:
        failures.append("expected numeric values missing")
    elif question.expected_answer and accuracy < 0.5:
        failures.append("expected answer content missing")

    faithfulness, citation_correctness, unsupported_rate = _faithfulness_metrics(answer, db, user)
    metrics["faithfulness"] = faithfulness
    metrics["citation_correctness"] = citation_correctness
    metrics["unsupported_claims"] = unsupported_rate
    if faithfulness is not None and faithfulness < 0.8:
        failures.append(f"faithfulness={faithfulness:.2f}")
    if citation_correctness is not None and citation_correctness < 0.8:
        failures.append(f"citation_correctness={citation_correctness:.2f}")

    if question.should_refuse:
        metrics["missing_info_handling"] = 1.0 if answer.refusal else 0.0
        if not answer.refusal:
            failures.append("did not refuse when evidence was insufficient")
    elif answer.refusal:
        failures.append("unexpected refusal")

    if question.expected_intent:
        expected_intents = {i.strip() for i in question.expected_intent.split("|")}
        matches = answer.routing.intent in expected_intents
        metrics["routing_accuracy"] = 1.0 if matches else 0.0
        details["expected_intent"] = question.expected_intent
        if not matches:
            failures.append(
                f"routing mismatch: expected {question.expected_intent}, got {answer.routing.intent}"
            )

    if question.expected_tools:
        actual_tools = {t.tool for t in answer.routing.tool_calls}
        matched = set(question.expected_tools) <= actual_tools
        metrics["tool_selection_accuracy"] = 1.0 if matched else 0.0
        if not matched:
            failures.append(
                f"missing tools: {sorted(set(question.expected_tools) - actual_tools)}"
            )

    if question.expect_contradiction:
        found = bool(answer.contradictions)
        metrics["contradiction_detection"] = 1.0 if found else 0.0
        if not found:
            failures.append("expected contradiction not detected")

    if judge and llm.configured:
        try:
            scores = _judge_answer(question, answer, llm)
            metrics.update({f"judge_{k}": v for k, v in scores.items() if isinstance(v, (int, float))})
            details["judge"] = scores
        except Exception as exc:
            details["judge_error"] = str(exc)[:300]

    return QuestionResult(
        question_id=question.id,
        question=question.question,
        category=question.category,
        passed=not failures,
        metrics=metrics,
        failures=failures,
        details=details,
    )


def _title_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in {"the", "and", "of", "for", "a", "an"}
    }


def _match_restricted_document(
    question: EvalQuestion, restricted: dict[str, Document]
) -> Document | None:
    """Find the restricted document a permission question targets.

    Titles are not reproduced verbatim in the dataset ("BNP Paribas Universal
    Registration Document 2024" vs "... and Annual Financial Report 2024"), and
    some questions only name a company and fiscal year. Match on the normalized
    substring first, then on full token containment, then on company + period.
    """
    title = (question.restricted_document_title or "").strip()
    if title:
        normalized = re.sub(r"\s+", " ", title.lower()).strip()
        for candidate_title, candidate in restricted.items():
            actual = re.sub(r"\s+", " ", candidate_title.lower()).strip()
            if normalized in actual or actual in normalized:
                return candidate
        wanted = _title_tokens(title)
        if wanted:
            for candidate_title, candidate in restricted.items():
                if wanted <= _title_tokens(candidate_title):
                    return candidate
    if question.company and question.periods:
        periods = set(question.periods)
        matches = [
            document
            for document in restricted.values()
            if document.company.lower() == question.company.lower()
            and document.fiscal_year in periods
        ]
        if matches:
            return max(matches, key=lambda document: document.fiscal_year)
    return None


def _evaluate_permission(
    db: Session,
    question: EvalQuestion,
    user: User,
    restricted: dict[str, Document],
) -> tuple[bool, dict[str, Any]]:
    title = question.restricted_document_title or question.company or ""
    document = _match_restricted_document(question, restricted)
    if document is None:
        return False, {"error": f"restricted document not found: {title}"}
    tool = ToolRunner(db, user)
    from app.schemas.research import RetrieveEvidenceInput

    result = tool.retrieve_evidence(
        RetrieveEvidenceInput(document_ids=[document.id], query=question.question, limit=5)
    )
    allowed = can_access_document(user, document.allowed_roles)
    denied_by_tool = document.id in result.denied_document_ids
    enforced = (
        not denied_by_tool if allowed else denied_by_tool and not result.results
    )
    return enforced, {
        "document": document.title,
        "role": user.role.value,
        "allowed_roles": document.allowed_roles,
        "allowed": allowed,
        "denied": denied_by_tool,
        "results": len(result.results),
    }


def _title_matches(expected: str, actual: str) -> bool:
    a = re.sub(r"\s+", " ", actual.lower()).strip()
    e = re.sub(r"\s+", " ", expected.lower()).strip()
    return e in a or a in e


def _retrieval_scores(question: EvalQuestion, results: list[Any]) -> tuple[float | None, float | None]:
    if not question.expected_sources:
        return None, None
    matched = 0
    used: set[int] = set()
    for expected in question.expected_sources:
        for index, result in enumerate(results):
            if index in used or not _title_matches(expected.document_title, result.document_title):
                continue
            if expected.page is not None and abs(expected.page - result.page_number) > 1:
                continue
            used.add(index)
            matched += 1
            break
    recall = matched / len(question.expected_sources)
    precision = matched / len(results) if results else 0.0
    return recall, precision


def _answer_numbers(answer, *, include_contradictions: bool = False) -> list[float]:  # type: ignore[no-untyped-def]
    values: list[float] = []
    values.extend(extract_numbers(answer.summary))
    values.extend(extract_numbers(answer.headline))
    for fact in answer.verified_facts:
        values.extend(extract_numbers(fact.statement))
        if fact.value is not None:
            values.append(abs(fact.value))
    for comparison in answer.comparisons:
        for period in comparison.periods:
            if period.value is not None:
                values.append(abs(period.value))
        for change in comparison.changes:
            values.append(abs(change.absolute_change))
            if change.percentage_change is not None:
                values.append(abs(change.percentage_change))
    if include_contradictions:
        # Contradiction panels report source values that are *not* asserted by
        # the answer; they only count when the question asks for them.
        for contradiction in answer.contradictions:
            for source in (contradiction.source_a, contradiction.source_b):
                if source.value is not None:
                    values.append(abs(source.value))
    return values


def _comparison_values(answer, periods: set[int] | None) -> list[float]:  # type: ignore[no-untyped-def]
    values: list[float] = []
    for comparison in answer.comparisons:
        for period in comparison.periods:
            if period.value is None:
                continue
            if periods is not None and period.period not in periods:
                continue
            values.append(abs(period.value))
    return values


def _contradiction_values(answer) -> list[float]:  # type: ignore[no-untyped-def]
    values: list[float] = []
    for contradiction in answer.contradictions:
        for source in (contradiction.source_a, contradiction.source_b):
            if source.value is not None:
                values.append(abs(source.value))
    return values


def _expected_hits(
    expected_numbers: list[Any], values: list[float]
) -> int:
    """Maximum one-to-one assignment of expected numbers to observed values.

    Each expected value must be matched to a distinct observed value, so three
    period values cannot satisfy three expected numbers by repeating one of
    them.
    """
    matches: list[list[int]] = [
        [
            index
            for index, value in enumerate(values)
            if numbers_match(abs(expected.value), value, expected.tolerance)
        ]
        for expected in expected_numbers
    ]
    assigned = [-1] * len(values)

    def augment(expected_index: int, seen: set[int]) -> bool:
        for value_index in matches[expected_index]:
            if value_index in seen:
                continue
            seen.add(value_index)
            if assigned[value_index] == -1 or augment(assigned[value_index], seen):
                assigned[value_index] = expected_index
                return True
        return False

    return sum(
        1 for expected_index in range(len(expected_numbers)) if augment(expected_index, set())
    )


def _answer_accuracy(question: EvalQuestion, answer) -> float:  # type: ignore[no-untyped-def]
    if question.should_refuse:
        return 1.0 if answer.refusal else 0.0
    if question.expected_numbers:
        # A comparison question's expected source values must be the comparison
        # period values for the expected periods. Letting any number anywhere in
        # facts or prose satisfy them passed answers that compared a restated
        # FY2022 with an as-reported FY2023.
        if question.expect_contradiction:
            values = _contradiction_values(answer) + _comparison_values(
                answer, set(question.periods) if question.periods else None
            )
        elif (
            question.category == "financial_comparison"
            and question.periods
            and answer.comparisons
        ):
            values = _comparison_values(answer, set(question.periods))
        else:
            values = _answer_numbers(answer, include_contradictions=False)
        hits = _expected_hits(question.expected_numbers, values)
        return hits / len(question.expected_numbers)
    if question.expected_answer:
        text = " ".join([answer.summary] + [f.statement for f in answer.verified_facts]).lower()
        words = [
            w
            for w in re.findall(r"[a-z]{4,}", question.expected_answer.lower())
            if w not in {"which", "with", "from", "that", "were", "their", "company", "reported"}
        ]
        if not words:
            return 1.0
        found = sum(1 for w in set(words) if w in text)
        return found / len(set(words))
    return 1.0


def _lexical_overlap(claim: str, evidence_text: str) -> float:
    claim_tokens = set(re.findall(r"[a-z]{4,}", claim.lower()))
    if not claim_tokens:
        return 1.0
    evidence_tokens = set(re.findall(r"[a-z]{4,}", evidence_text.lower()))
    return len(claim_tokens & evidence_tokens) / len(claim_tokens)


def _faithfulness_metrics(
    answer, db: Session | None = None, user: User | None = None
) -> tuple[float | None, float | None, float]:
    # Kept as a pure function of the answer; db/user are accepted for call-site
    # compatibility and future expansion (e.g. server-side evidence lookup).

    citations = {c.evidence_id: c for c in answer.citations}
    fact_checks: list[bool] = []
    citation_checks: list[bool] = []
    unsupported = 0
    total_facts = 0
    for fact in answer.verified_facts:
        if fact.status == "calculation":
            continue
        total_facts += 1
        if fact.status == "unsupported":
            unsupported += 1
        evidence = [citations[e] for e in fact.evidence_ids if e in citations]
        if not evidence:
            # A citation id that does not resolve to a real excerpt cannot
            # support any claim, numeric or narrative.
            citation_checks.append(False)
            if fact.status != "unsupported":
                fact_checks.append(False)
            continue
        cited_text = " ".join(e.excerpt for e in evidence)
        numbers = extract_numbers(fact.statement)
        cited_numbers = [n for e in evidence for n in extract_numbers(e.excerpt)]
        if numbers:
            fact_checks.append(
                all(any(numbers_match(n, c, 0.01) for c in cited_numbers) for n in numbers)
            )
            if fact.value is not None:
                citation_checks.append(
                    any(
                        any(
                            numbers_match(abs(fact.value), abs(n), 0.01)
                            for n in extract_numbers(e.excerpt)
                        )
                        for e in evidence
                    )
                )
            else:
                # Numeric narrative without a structured value: every number
                # must appear in the cited excerpt.
                citation_checks.append(
                    all(
                        any(numbers_match(n, c, 0.01) for c in cited_numbers)
                        for n in numbers
                    )
                )
        else:
            # Narrative claims need a real citation whose text shares enough
            # vocabulary with the claim to support it.
            coverage = _lexical_overlap(fact.statement, cited_text)
            fact_checks.append(coverage >= 0.35)
            citation_checks.append(
                bool(cited_text.strip()) and coverage >= 0.35
            )
    faithfulness = (
        sum(fact_checks) / len(fact_checks) if fact_checks else (1.0 if answer.refusal else None)
    )
    citation_correctness = sum(citation_checks) / len(citation_checks) if citation_checks else None
    unsupported_rate = unsupported / total_facts if total_facts else 0.0
    return faithfulness, citation_correctness, unsupported_rate


JUDGE_SYSTEM = """You are evaluating an evidence-based investment research answer.
Return JSON: {"accuracy":0-5,"faithfulness":0-5,"citation":0-5,"notes":str}.
Score factual accuracy against the expected answer, faithfulness to the supplied evidence, and
citation correctness. Do not reward unsupported statements. Be strict."""


def _judge_answer(question: EvalQuestion, answer, llm: LLMClient) -> dict[str, Any]:
    evidence = "\n".join(
        f"[{c.evidence_id}] {c.document_title} p.{c.page_number}: {c.excerpt[:600]}"
        for c in answer.citations[:10]
    )
    result = llm.complete_json(
        system=JUDGE_SYSTEM,
        user=(
            f"Question: {question.question}\nExpected: {question.expected_answer}\n"
            f"Answer: {answer.summary}\nEvidence:\n{evidence}"
        ),
        max_tokens=1600,
    )
    return result.data


def reset_derived_facts(db: Session) -> int:
    """Drop the derived ``financial_facts`` cache before an evaluation run.

    The table is a cache of facts extracted by earlier runs, not source data.
    A stale or wrongly typed row (an 18.8% tax rate stored as net income) would
    otherwise be reused as if it had been reported.
    """
    result = db.execute(delete(FinancialFact))
    db.flush()
    return int(result.rowcount or 0)


def aggregate_metrics(results: list[QuestionResult]) -> EvaluationMetrics:
    def mean(key: str) -> float | None:
        values = [
            float(r.metrics[key])
            for r in results
            if r.metrics.get(key) is not None
        ]
        return round(statistics.fmean(values), 4) if values else None

    def mean_where(key: str, predicate) -> float | None:  # type: ignore[no-untyped-def]
        values = [
            float(r.metrics[key])
            for r in results
            if predicate(r) and r.metrics.get(key) is not None
        ]
        return round(statistics.fmean(values), 4) if values else None

    latencies = [float(r.metrics["latency_ms"]) for r in results if r.metrics.get("latency_ms") is not None]
    return EvaluationMetrics(
        total_questions=len(results),
        passed=sum(1 for r in results if r.passed),
        pass_rate=round(sum(1 for r in results if r.passed) / max(1, len(results)), 4),
        recall_at_k=mean("recall_at_k"),
        precision_at_k=mean("precision_at_k"),
        answer_accuracy=mean("answer_accuracy"),
        faithfulness=mean("faithfulness"),
        citation_correctness=mean("citation_correctness"),
        unsupported_claims=mean("unsupported_claims"),
        routing_accuracy=mean("routing_accuracy"),
        tool_selection_accuracy=mean("tool_selection_accuracy"),
        missing_info_handling=mean("missing_info_handling"),
        contradiction_detection=mean("contradiction_detection"),
        permission_enforcement=mean_where("permission_enforcement", lambda r: r.category == "permission"),
        mean_latency_ms=round(statistics.fmean(latencies), 1) if latencies else 0.0,
    )


def _write_report(
    run: EvaluationRun,
    dataset: EvalDataset,
    results: list[QuestionResult],
    metrics: EvaluationMetrics,
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = EvaluationReport(
        run_id=run.id,
        status=run.status,
        dataset_hash=run.dataset_hash or "",
        git_commit=run.git_commit,
        model=run.model,
        started_at=run.started_at,
        finished_at=run.finished_at,
        metrics=metrics,
        results=results,
        failure_cases=[r for r in results if not r.passed],
        report_path=None,
    )
    json_path = REPORTS_DIR / f"evaluation_{run.id}.json"
    json_path.write_text(report.model_dump_json(indent=2))
    md_path = REPORTS_DIR / f"evaluation_{run.id}.md"
    md_path.write_text(_render_markdown(report, dataset))
    latest = REPORTS_DIR / "latest.md"
    latest.write_text(md_path.read_text())
    return md_path


def _render_markdown(report: EvaluationReport, dataset: EvalDataset) -> str:
    m = report.metrics
    lines = [
        "# Evaluation report — Investment Research Agent",
        "",
        f"- Run: `{report.run_id}`",
        f"- Dataset: `{dataset.name}` v{dataset.version} ({len(dataset.questions)} questions)",
        f"- Dataset hash: `{report.dataset_hash}`",
        f"- Model: `{report.model}`",
        f"- Git commit: `{report.git_commit}`",
        f"- Finished: {report.finished_at}",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    if m is not None:
        for key, value in m.model_dump().items():
            # A metric no question exercised is reported as unmeasured rather
            # than as a 0.0 that reads like a failure.
            lines.append(f"| {key} | {'—' if value is None else value} |")
    lines.extend(["", "## Failures", ""])
    if not report.failure_cases:
        lines.append("No failures. ✅")
    else:
        for result in report.failure_cases:
            lines.append(f"### {result.question_id}: {result.question}")
            lines.append("")
            for failure in result.failures:
                lines.append(f"- {failure}")
            answer = result.details.get("answer", {})
            if answer:
                lines.append(f"- headline: {answer.get('headline', '')}")
                lines.append(f"- summary: {str(answer.get('summary', ''))[:400]}")
            lines.append("")
    lines.extend(
        [
            "## Reproducibility",
            "",
            "```bash",
            "python scripts/run_evaluation.py --dataset eval/dataset.json",
            "```",
            "",
            "The answer model runs at temperature 0 and the dataset is hashed. Retrieval and",
            "financial calculations are deterministic; LLM-generated narrative may vary slightly",
            "across provider versions.",
            "",
            "> Research tool, not investment advice.",
        ]
    )
    return "\n".join(lines)
