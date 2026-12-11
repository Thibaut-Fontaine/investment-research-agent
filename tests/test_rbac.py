import pytest

from app.db.models import DocumentType, UserRole
from app.ingestion.service import ingest_pdf
from app.retrieval.service import find_documents, page_text
from app.schemas.research import SearchDocumentsInput
from app.tools.service import ToolRunner

pytestmark = pytest.mark.integration


@pytest.fixture
def restricted_document(db_session, users, synthetic_pdfs):
    document = ingest_pdf(
        db_session,
        pdf_path=synthetic_pdfs[2022],
        title="BNP Paribas Credit Review 2024 (restricted)",
        company="BNP Paribas",
        ticker="BNP",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        allowed_roles=[UserRole.CREDIT_ANALYST.value, UserRole.ADMINISTRATOR.value],
        uploaded_by=users[UserRole.ADMINISTRATOR],
    )
    return document


def test_equity_analyst_cannot_list_restricted_document(
    db_session, users, restricted_document
):
    visible = find_documents(db_session, users[UserRole.EQUITY_ANALYST])
    assert restricted_document.id not in {d.id for d in visible}
    credit_visible = find_documents(db_session, users[UserRole.CREDIT_ANALYST])
    assert restricted_document.id in {d.id for d in credit_visible}


def test_unauthorized_search_never_returns_restricted_chunks(
    db_session, users, restricted_document
):
    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST])
    result = runner.search_documents(
        SearchDocumentsInput(query="BNP Paribas revenue 2024", limit=10)
    )
    assert all(r.document_id != restricted_document.id for r in result.results)
    assert result.results == []

    credit = ToolRunner(db_session, users[UserRole.CREDIT_ANALYST])
    allowed = credit.search_documents(
        SearchDocumentsInput(query="BNP Paribas revenue 2024", limit=10)
    )
    assert any(r.document_id == restricted_document.id for r in allowed.results)


def test_page_access_denied_for_unauthorized_role(
    db_session, users, restricted_document
):
    from app.core.exceptions import PermissionDeniedError

    with pytest.raises(PermissionDeniedError):
        page_text(db_session, users[UserRole.EQUITY_ANALYST], restricted_document.id, 1)
    document, text, _ = page_text(
        db_session, users[UserRole.CREDIT_ANALYST], restricted_document.id, 1
    )
    assert document.id == restricted_document.id
    assert "BNP Paribas" in text


def test_admin_bypasses_restrictions(db_session, users, restricted_document):
    visible = find_documents(db_session, users[UserRole.ADMINISTRATOR])
    assert restricted_document.id in {d.id for d in visible}


def test_equity_cannot_probe_another_users_restricted_document(
    db_session, users, restricted_document
):
    from app.core.exceptions import PermissionDeniedError
    from app.schemas.research import CheckPermissionInput

    runner = ToolRunner(db_session, users[UserRole.EQUITY_ANALYST])
    with pytest.raises(PermissionDeniedError):
        runner.check_document_permissions(
            CheckPermissionInput(
                user_id=users[UserRole.EQUITY_ANALYST].id,
                document_id=restricted_document.id,
            )
        )


def test_document_owner_can_probe_own_document(db_session, users, synthetic_pdfs):
    from app.schemas.research import CheckPermissionInput

    equity = users[UserRole.EQUITY_ANALYST]
    document = ingest_pdf(
        db_session,
        pdf_path=synthetic_pdfs[2022],
        title="Equity private note",
        company="Schneider Electric",
        ticker="SU",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2022,
        allowed_roles=[UserRole.CREDIT_ANALYST.value],
        uploaded_by=equity,
    )
    result = ToolRunner(db_session, equity).check_document_permissions(
        CheckPermissionInput(user_id=equity.id, document_id=document.id)
    )
    assert result.allowed is False
    assert result.required_roles == ["credit_analyst"]
