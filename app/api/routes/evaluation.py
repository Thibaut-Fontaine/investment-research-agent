import logging
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.llm import get_llm
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError, NotFoundError
from app.core.security import require_admin
from app.db.models import EvaluationResult, EvaluationRun, User
from app.db.session import get_db, get_session_factory
from app.schemas.evaluation import (
    EvalDataset,
    EvaluationReport,
    EvaluationRunList,
    EvaluationRunRequest,
    EvaluationRunSummary,
    QuestionResult,
)
from app.services.evaluation_service import (
    DEFAULT_DATASET,
    create_run,
    execute_run,
    load_dataset,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/evaluation", tags=["evaluation"])


def _summary(run: EvaluationRun) -> EvaluationRunSummary:
    return EvaluationRunSummary(
        id=run.id,
        status=run.status,
        dataset_hash=run.dataset_hash,
        model=run.model,
        git_commit=run.git_commit,
        metrics=run.metrics,
        report_path=run.report_path,
        started_at=run.started_at,
        finished_at=run.finished_at,
        error=run.error,
    )


def _safe_dataset_path(path: str | None) -> Path:
    dataset_path = Path(path or DEFAULT_DATASET).resolve()
    eval_dir = (DEFAULT_DATASET.parent).resolve()
    if eval_dir not in dataset_path.parents and dataset_path != DEFAULT_DATASET.resolve():
        raise AppError("Dataset path must live under eval/.", status_code=422)
    if not dataset_path.exists():
        raise NotFoundError("Dataset file not found.")
    return dataset_path


def _run_in_background(
    run_id: UUID,
    user_id: UUID,
    settings: Settings,
    dataset_path: str | None,
    limit: int | None,
    judge: bool,
) -> None:
    session = get_session_factory()()
    try:
        run = session.get(EvaluationRun, run_id)
        user = session.get(User, user_id)
        dataset, _ = load_dataset(dataset_path)
        if run is None or user is None:
            return
        execute_run(
            session,
            run,
            dataset,
            settings=settings,
            llm=get_llm(settings),
            judge=judge,
            limit=limit,
        )
    except Exception:
        logger.exception("evaluation background run failed", extra={"run_id": str(run_id)})
    finally:
        session.close()


@router.post("/run", response_model=EvaluationRunSummary, status_code=202)
def start_evaluation(
    payload: EvaluationRunRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    user: User = Depends(require_admin),
    settings: Settings = Depends(get_settings),
) -> EvaluationRunSummary:
    path = _safe_dataset_path(payload.dataset_path)
    dataset, dataset_hash = load_dataset(path)
    llm = get_llm(settings)
    run = create_run(db, dataset_hash, settings, llm)
    background_tasks.add_task(
        _run_in_background,
        run.id,
        user.id,
        settings,
        str(path),
        payload.limit,
        payload.judge,
    )
    return _summary(run)


@router.get("/runs", response_model=EvaluationRunList)
def list_runs(
    limit: int = 20,
    db: Session = Depends(get_db),
    user: User = Depends(require_admin),
) -> EvaluationRunList:
    runs = list(
        db.scalars(
            select(EvaluationRun).order_by(EvaluationRun.started_at.desc()).limit(limit)
        ).all()
    )
    return EvaluationRunList(items=[_summary(r) for r in runs], total=len(runs))


@router.get("/runs/{run_id}", response_model=EvaluationReport)
def get_run(
    run_id: UUID,
    db: Session = Depends(get_db),
    user: User = Depends(require_admin),
) -> EvaluationReport:
    run = db.get(EvaluationRun, run_id)
    if run is None:
        raise NotFoundError("Evaluation run not found.")
    results = [
        QuestionResult(
            question_id=r.question_id,
            question=(r.details or {}).get("question", ""),
            category=(r.details or {}).get("category", ""),
            passed=r.passed,
            metrics=r.metrics or {},
            failures=(r.details or {}).get("failures", []),
            details=r.details or {},
        )
        for r in db.scalars(
            select(EvaluationResult).where(EvaluationResult.run_id == run_id)
        ).all()
    ]
    from app.schemas.evaluation import EvaluationMetrics

    metrics = EvaluationMetrics.model_validate(run.metrics) if run.metrics else None
    return EvaluationReport(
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
        report_path=run.report_path,
    )


@router.get("/dataset", response_model=EvalDataset)
def get_dataset(
    dataset_path: str | None = None,
    user: User = Depends(require_admin),
) -> EvalDataset:
    dataset, _ = load_dataset(_safe_dataset_path(dataset_path))
    return dataset
