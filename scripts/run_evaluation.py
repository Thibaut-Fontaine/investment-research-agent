#!/usr/bin/env python
"""Run the reproducible evaluation suite and write JSON + Markdown reports."""

import argparse
import shutil
from pathlib import Path

from sqlalchemy import select

from app.agents.llm import NullLLM, get_llm
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.models import EvaluationResult, User, UserRole
from app.db.session import get_session_factory
from app.services.evaluation_service import (
    DEFAULT_DATASET,
    create_run,
    execute_run,
    load_dataset,
    reset_derived_facts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--judge", action="store_true", help="Add LLM-as-judge scores")
    parser.add_argument("--offline", action="store_true", help="Use deterministic fallbacks only")
    parser.add_argument("--output", default=None, help="Copy the Markdown report here")
    parser.add_argument(
        "--keep-facts",
        action="store_true",
        help="Reuse the cached financial_facts table instead of clearing it",
    )
    args = parser.parse_args()
    configure_logging()
    settings = get_settings()
    dataset, dataset_hash = load_dataset(args.dataset)
    session = get_session_factory()()
    try:
        admin = session.scalar(select(User).where(User.role == UserRole.ADMINISTRATOR))
        if admin is None:
            raise SystemExit("No admin user. Run scripts/seed_users.py first.")
        if not args.keep_facts:
            # financial_facts is a cache of derived rows; a run must not inherit
            # values extracted (or mistyped) by an earlier run.
            cleared = reset_derived_facts(session)
            session.commit()
            print(f"cleared {cleared} derived financial fact(s)")
        llm = NullLLM() if args.offline else get_llm(settings)
        run = create_run(session, dataset_hash, settings, llm)
        run = execute_run(
            session,
            run,
            dataset,
            settings=settings,
            llm=llm,
            judge=args.judge,
            limit=args.limit,
            top_k=args.top_k,
        )
        metrics = run.metrics or {}
        print(f"run {run.id}: {run.status}")
        for key, value in metrics.items():
            print(f"  {key}: {value}")
        if run.report_path:
            print(f"report: {run.report_path}")
            if args.output:
                target = Path(args.output)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(run.report_path, target)
                print(f"copied to {target}")
            failures = session.scalars(
                select(EvaluationResult)
                .where(EvaluationResult.run_id == run.id)
                .where(EvaluationResult.passed.is_(False))
            ).all()
            print(f"failures: {len(failures)}")
    finally:
        session.close()


if __name__ == "__main__":
    main()
