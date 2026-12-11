import os
from pathlib import Path

import pytest

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg2://invest:invest@localhost:5434/invest_test"
)

# Must be set before importing application modules: settings are cached.
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
os.environ["LLM_API_KEY"] = ""
os.environ["EMBEDDING_BACKEND"] = "hash"
os.environ["DENSE_EMBEDDING_COMPANIES"] = "[]"
os.environ["AUTO_INIT_DB"] = "false"
os.environ["DEMO_MODE"] = "true"
os.environ["ENVIRONMENT"] = "test"
os.environ["DEMO_EQUITY_KEY"] = "equity-test-key"
os.environ["DEMO_ESG_KEY"] = "esg-test-key"
os.environ["DEMO_CREDIT_KEY"] = "credit-test-key"
os.environ["DEMO_ADMIN_KEY"] = "admin-test-key"

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.security import hash_api_key  # noqa: E402
from app.db.init import init_db  # noqa: E402
from app.db.models import User, UserRole  # noqa: E402
from app.db.session import get_db, get_session_factory, reset_engine  # noqa: E402
from app.main import create_app  # noqa: E402

get_settings.cache_clear()
reset_engine()

KEYS = {
    UserRole.EQUITY_ANALYST: "equity-test-key",
    UserRole.ESG_ANALYST: "esg-test-key",
    UserRole.CREDIT_ANALYST: "credit-test-key",
    UserRole.ADMINISTRATOR: "admin-test-key",
}
EMAILS = {
    UserRole.EQUITY_ANALYST: "equity@test.local",
    UserRole.ESG_ANALYST: "esg@test.local",
    UserRole.CREDIT_ANALYST: "credit@test.local",
    UserRole.ADMINISTRATOR: "admin@test.local",
}


@pytest.fixture(scope="session")
def schema():
    init_db(drop=True)
    yield


@pytest.fixture
def db_session(schema) -> Session:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


@pytest.fixture(autouse=True)
def clean_database(request):
    if not request.node.get_closest_marker("integration"):
        yield
        return
    session = request.getfixturevalue("db_session")
    session.execute(
        text(
            "TRUNCATE users, documents, chunks, tables, financial_facts, "
            "research_queries, evaluation_runs, evaluation_results RESTART IDENTITY CASCADE"
        )
    )
    session.commit()
    for role, key in KEYS.items():
        session.add(
            User(
                email=EMAILS[role],
                name=role.value.replace("_", " ").title(),
                role=role,
                api_key_hash=hash_api_key(key),
            )
        )
    session.commit()
    yield


@pytest.fixture
def users(db_session) -> dict[UserRole, User]:
    return {role: db_session.query(User).filter(User.email == EMAILS[role]).one() for role in KEYS}


@pytest.fixture
def client(db_session):
    app = create_app()

    def override_get_db():
        session = get_session_factory()()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture
def auth_headers() -> dict[str, dict[str, str]]:
    return {
        role.value: {"X-API-Key": key}
        for role, key in KEYS.items()
    }


@pytest.fixture
def synthetic_pdfs(tmp_path: Path) -> dict[int, Path]:
    import fitz

    paths: dict[int, Path] = {}
    values = {2022: (41635, 3500), 2023: (45000, 3900), 2024: (48200, 4200)}
    for year, (revenue, income) in values.items():
        path = tmp_path / f"schneider_{year}.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 100), f"Schneider Electric Annual Report {year}", fontsize=18)
        page.insert_text((72, 140), f"Consolidated key figures for fiscal year {year}.", fontsize=11)
        page.insert_text((72, 180), f"Revenue {revenue:,} million euros", fontsize=11)
        page.insert_text((72, 200), f"Net income {income:,} million euros", fontsize=11)
        page.insert_text((72, 220), "Employees 150,000 people", fontsize=11)
        doc.save(path)
        doc.close()
        paths[year] = path
    return paths


@pytest.fixture
def ingested_corpus(db_session, users, synthetic_pdfs) -> list:
    from app.db.models import DocumentType
    from app.ingestion.service import ingest_pdf

    documents = []
    for year, path in synthetic_pdfs.items():
        documents.append(
            ingest_pdf(
                db_session,
                pdf_path=path,
                title=f"Schneider Electric Annual Report {year}",
                company="Schneider Electric",
                ticker="SU",
                doc_type=DocumentType.ANNUAL_REPORT,
                fiscal_year=year,
                source_url=f"https://example.com/schneider-{year}.pdf",
                uploaded_by=users[UserRole.ADMINISTRATOR],
            )
        )
    return documents
