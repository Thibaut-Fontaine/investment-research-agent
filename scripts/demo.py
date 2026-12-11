#!/usr/bin/env python
"""Run the seven demonstration scenarios against the indexed corpus.

Usage:
    python scripts/demo.py            # uses the configured LLM
    python scripts/demo.py --offline  # deterministic fallback, no API key
"""

import argparse
import textwrap

from sqlalchemy import select

from app.agents.llm import NullLLM, get_llm
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.models import Document, User, UserRole
from app.db.session import get_session_factory
from app.schemas.research import RetrieveEvidenceInput
from app.services.research_service import ask_question
from app.tools.service import ToolRunner


def _show(query) -> None:  # type: ignore[no-untyped-def]
    answer = query.answer or {}
    print(f"\nQ: {query.question}")
    print(f"status={query.status} intent={query.intent} latency={query.latency_ms}ms")
    if answer.get("refusal"):
        print("REFUSAL: insufficient evidence")
    print(f"HEADLINE: {answer.get('headline')}")
    summary = answer.get("summary") or ""
    print(textwrap.fill(summary, width=110, initial_indent="  ", subsequent_indent="  "))
    for comparison in answer.get("comparisons", []):
        print(f"  COMPARISON {comparison['metric']}:")
        for period in comparison["periods"]:
            print(
                f"    FY{period['period']}: {period['value']} {period.get('currency') or ''} "
                f"{period.get('unit') or ''} {period['evidence_ids']}"
            )
        for change in comparison["changes"]:
            print(
                f"    FY{change['from_period']}→FY{change['to_period']}: "
                f"{change['absolute_change']} ({change['percentage_change']}%)"
            )
    for contradiction in answer.get("contradictions", []):
        print(f"  CONTRADICTION: {contradiction['description']}")
    if answer.get("missing_evidence"):
        print("  MISSING:")
        for item in answer["missing_evidence"]:
            print(f"    - {item}")
    for citation in answer.get("citations", [])[:4]:
        print(
            f"  [{citation['evidence_id']}] {citation['document_title']} "
            f"p.{citation['page_number']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    configure_logging()
    settings = get_settings()
    llm = NullLLM() if args.offline else get_llm(settings)
    session = get_session_factory()()
    try:
        admin = session.scalar(select(User).where(User.role == UserRole.ADMINISTRATOR))
        equity = session.scalar(select(User).where(User.role == UserRole.EQUITY_ANALYST))
        credit = session.scalar(select(User).where(User.role == UserRole.CREDIT_ANALYST))
        if not admin or not equity or not credit:
            raise SystemExit("Users not seeded. Run scripts/seed_users.py.")

        print("=" * 110)
        print("1. Financial performance across three periods")
        _show(
            ask_question(
                session,
                admin,
                "Compare Sanofi's net sales across FY2022, FY2023 and FY2024 and calculate the changes.",
                settings=settings,
                llm=llm,
            )
        )

        print("\n" + "=" * 110)
        print("2. ESG indicator retrieval")
        _show(
            ask_question(
                session,
                admin,
                "What were Sanofi's Scope 1 and 2 emissions in FY2024?",
                settings=settings,
                llm=llm,
            )
        )

        print("\n" + "=" * 110)
        print("3. Cross-document contradiction (FY2023 net sales scope change)")
        _show(
            ask_question(
                session,
                admin,
                "Do Sanofi's FY2023 and FY2024 annual reports conflict on FY2023 net sales?",
                settings=settings,
                llm=llm,
            )
        )

        print("\n" + "=" * 110)
        print("4. Insufficient evidence: refuse, do not speculate")
        _show(
            ask_question(
                session,
                admin,
                "What was Sanofi's revenue in FY2025?",
                settings=settings,
                llm=llm,
            )
        )

        print("\n" + "=" * 110)
        print("5. Out-of-scope company")
        _show(
            ask_question(
                session,
                equity,
                "What was Apple's revenue in FY2024?",
                settings=settings,
                llm=llm,
            )
        )

        print("\n" + "=" * 110)
        print("6. Restricted-document retrieval is denied before generation")
        restricted = session.scalar(
            select(Document)
            .where(Document.company == "BNP Paribas", Document.fiscal_year == 2024)
            .limit(1)
        )
        if restricted is None:
            print("  restricted BNP document not found")
        else:
            equity_tool = ToolRunner(session, equity, settings)
            denied = equity_tool.retrieve_evidence(
                RetrieveEvidenceInput(
                    document_ids=[restricted.id],
                    query="net banking income",
                    limit=3,
                )
            )
            print(f"  document: {restricted.title}")
            print(f"  equity analyst denied document ids: {denied.denied_document_ids}")
            print(f"  equity analyst retrieved passages: {len(denied.results)}")
            credit_tool = ToolRunner(session, credit, settings)
            allowed = credit_tool.retrieve_evidence(
                RetrieveEvidenceInput(
                    document_ids=[restricted.id],
                    query="net banking income",
                    limit=3,
                )
            )
            print(f"  credit analyst retrieved passages: {len(allowed.results)}")

        print("\n" + "=" * 110)
        print("7. Document counts by role")
        for label, user in (("equity", equity), ("credit", credit), ("admin", admin)):
            count = len(
                session.scalars(
                    select(Document).where(
                        Document.allowed_roles.contains([user.role.value])
                        if user.role != UserRole.ADMINISTRATOR
                        else Document.id.is_not(None)
                    )
                ).all()
            )
            print(f"  {label}: {count} visible documents")
    finally:
        session.close()


if __name__ == "__main__":
    main()
