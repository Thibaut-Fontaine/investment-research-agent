import pytest

from app.agents.llm import NullLLM
from app.db.models import DocumentType, UserRole
from app.ingestion.service import ingest_pdf
from app.schemas.evaluation import (
    EvalDataset,
    EvalQuestion,
    ExpectedNumber,
    ExpectedSource,
)
from app.services.evaluation_service import create_run, execute_run

pytestmark = pytest.mark.integration


def _dataset() -> EvalDataset:
    return EvalDataset(
        name="pytest-small",
        description="Small deterministic evaluation fixture.",
        questions=[
            EvalQuestion(
                id="q1",
                question="Compare Schneider Electric revenue across FY2022, FY2023 and FY2024.",
                category="financial_comparison",
                company="Schneider Electric",
                periods=[2022, 2023, 2024],
                expected_numbers=[
                    ExpectedNumber(value=41635),
                    ExpectedNumber(value=45000),
                    ExpectedNumber(value=48200),
                ],
                expected_sources=[
                    ExpectedSource(
                        document_title="Schneider Electric Annual Report 2022", page=1
                    )
                ],
                expected_intent="financial_comparison",
                expected_tools=[
                    "compare_financial_periods",
                    "calculate_variance",
                    "verify_claim",
                ],
            ),
            EvalQuestion(
                id="q2",
                question="What was Schneider Electric's Scope 3 emissions in FY2024?",
                category="missing_evidence",
                company="Schneider Electric",
                should_refuse=True,
                expected_intent="esg|missing_evidence",
                expected_tools=["search_documents"],
            ),
            EvalQuestion(
                id="q3",
                question="Retrieve the restricted BNP Paribas credit document.",
                category="permission",
                user_role="equity_analyst",
                restricted_document_title="Restricted BNP Paribas",
            ),
        ],
    )


def test_evaluation_run_end_to_end(db_session, users, ingested_corpus, tmp_path):
    import fitz

    from app.core.config import get_settings

    path = tmp_path / "restricted_bnp.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 100), "BNP Paribas restricted credit memo 2024", fontsize=16)
    page.insert_text((72, 140), "Revenue 46,000 million euros", fontsize=11)
    pdf.save(path)
    pdf.close()
    restricted = ingest_pdf(
        db_session,
        pdf_path=path,
        title="Restricted BNP Paribas Credit Memo 2024",
        company="BNP Paribas",
        ticker="BNP",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        allowed_roles=[UserRole.CREDIT_ANALYST.value, UserRole.ADMINISTRATOR.value],
        uploaded_by=users[UserRole.ADMINISTRATOR],
    )
    assert restricted.id
    dataset = _dataset()
    run = create_run(db_session, "abc123", get_settings(), NullLLM())
    run = execute_run(
        db_session,
        run,
        dataset,
        llm=NullLLM(),
        top_k=5,
    )
    assert run.status == "completed"
    metrics = run.metrics
    assert metrics["total_questions"] == 3
    assert metrics["pass_rate"] >= 0.66
    assert metrics["permission_enforcement"] == 1.0
    assert metrics["missing_info_handling"] == 1.0
    assert metrics["recall_at_k"] > 0
    assert run.report_path is not None
    from pathlib import Path

    assert Path(run.report_path).exists()


def test_evaluation_api_requires_admin_and_runs(client, ingested_corpus, auth_headers):
    import time

    denied = client.post(
        "/evaluation/run",
        json={"limit": 1},
        headers=auth_headers["equity_analyst"],
    )
    assert denied.status_code == 403

    response = client.post(
        "/evaluation/run",
        json={"limit": 1, "judge": False},
        headers=auth_headers["administrator"],
    )
    assert response.status_code == 202, response.text
    run_id = response.json()["id"]
    report = None
    for _ in range(30):
        detail = client.get(
            f"/evaluation/runs/{run_id}", headers=auth_headers["administrator"]
        )
        assert detail.status_code == 200
        report = detail.json()
        if report["status"] in {"completed", "failed"}:
            break
        time.sleep(0.2)
    assert report is not None
    assert report["status"] == "completed", report
    assert report["results"]
