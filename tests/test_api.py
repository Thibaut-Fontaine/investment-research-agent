
import pytest

pytestmark = pytest.mark.integration


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["database"] == "ok"
    assert body["status"] == "ok"


def test_auth_me_and_demo_users(client, auth_headers):
    me = client.get("/auth/me", headers=auth_headers["equity_analyst"])
    assert me.status_code == 200
    assert me.json()["role"] == "equity_analyst"
    demo = client.get("/auth/demo-users")
    assert demo.status_code == 200
    assert len(demo.json()["users"]) == 4
    missing = client.get("/documents")
    assert missing.status_code == 401


def test_documents_listing_and_detail(client, ingested_corpus, auth_headers):
    response = client.get("/documents", headers=auth_headers["equity_analyst"])
    assert response.status_code == 200
    assert response.json()["total"] == 3
    document = response.json()["items"][0]
    detail = client.get(f"/documents/{document['id']}", headers=auth_headers["equity_analyst"])
    assert detail.status_code == 200
    assert detail.json()["chunk_count"] >= 1
    page = client.get(
        f"/documents/{document['id']}/pages/1", headers=auth_headers["equity_analyst"]
    )
    assert page.status_code == 200
    assert "Schneider" in page.json()["text"]


def test_document_not_found(client, auth_headers):
    response = client.get(
        "/documents/00000000-0000-0000-0000-000000000000",
        headers=auth_headers["equity_analyst"],
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_upload_requires_admin(client, auth_headers, synthetic_pdfs):
    with open(synthetic_pdfs[2024], "rb") as fh:
        response = client.post(
            "/documents/upload",
            headers=auth_headers["equity_analyst"],
            files={"file": ("report.pdf", fh, "application/pdf")},
            data={
                "title": "Test report",
                "company": "Schneider Electric",
                "doc_type": "annual_report",
                "fiscal_year": "2024",
            },
        )
    assert response.status_code == 403


def test_upload_and_research_flow(client, auth_headers, synthetic_pdfs):
    with open(synthetic_pdfs[2022], "rb") as fh:
        upload = client.post(
            "/documents/upload",
            headers=auth_headers["administrator"],
            files={"file": ("report.pdf", fh, "application/pdf")},
            data={
                "title": "Schneider Electric Annual Report 2022",
                "company": "Schneider Electric",
                "ticker": "SU",
                "doc_type": "annual_report",
                "fiscal_year": "2022",
                "source_url": "https://example.com/report.pdf",
            },
        )
    assert upload.status_code == 201, upload.text
    document_id = upload.json()["document"]["id"]
    detail = client.get(f"/documents/{document_id}", headers=auth_headers["administrator"])
    assert detail.status_code == 200
    assert detail.json()["status"] == "ready"

    query = client.post(
        "/research/query",
        headers=auth_headers["equity_analyst"],
        json={"question": "What was Schneider Electric revenue in FY2022?"},
    )
    assert query.status_code == 200, query.text
    answer = query.json()["answer"]
    assert answer["refusal"] is False
    assert any(f["value"] == 41635 for f in answer["verified_facts"])
    assert answer["citations"]

    history = client.get("/research/history", headers=auth_headers["equity_analyst"])
    assert history.status_code == 200
    assert history.json()["total"] == 1


def test_research_refuses_out_of_scope(client, ingested_corpus, auth_headers):
    response = client.post(
        "/research/query",
        headers=auth_headers["equity_analyst"],
        json={"question": "What was Apple's revenue in 2024?"},
    )
    assert response.status_code == 200
    answer = response.json()["answer"]
    assert answer["refusal"] is True
    assert answer["missing_evidence"]


def test_tools_endpoint(client, auth_headers):
    response = client.get("/research/tools", headers=auth_headers["equity_analyst"])
    assert response.status_code == 200
    assert "verify_claim" in response.json()["tools"]


def test_restricted_document_api_access(
    client, db_session, users, synthetic_pdfs, auth_headers
):
    from app.db.models import DocumentType, UserRole
    from app.ingestion.service import ingest_pdf

    document = ingest_pdf(
        db_session,
        pdf_path=synthetic_pdfs[2024],
        title="Restricted credit memo",
        company="BNP Paribas",
        ticker="BNP",
        doc_type=DocumentType.ANNUAL_REPORT,
        fiscal_year=2024,
        allowed_roles=[UserRole.CREDIT_ANALYST.value, UserRole.ADMINISTRATOR.value],
        uploaded_by=users[UserRole.ADMINISTRATOR],
    )
    denied = client.get(f"/documents/{document.id}", headers=auth_headers["equity_analyst"])
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "permission_denied"
    denied_file = client.get(
        f"/documents/{document.id}/file", headers=auth_headers["equity_analyst"]
    )
    assert denied_file.status_code == 403
    allowed = client.get(f"/documents/{document.id}", headers=auth_headers["credit_analyst"])
    assert allowed.status_code == 200
    listing = client.get("/documents", headers=auth_headers["equity_analyst"])
    assert document.id.__str__() not in {item["id"] for item in listing.json()["items"]}


def test_research_rejects_wildcard_company_filter(client, ingested_corpus, auth_headers):
    response = client.post(
        "/research/query",
        headers=auth_headers["equity_analyst"],
        json={
            "question": "Compare Schneider Electric revenue across FY2022 and FY2023.",
            "filters": {"company": "%"},
        },
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_research_rejects_unknown_company_filter(client, ingested_corpus, auth_headers):
    response = client.post(
        "/research/query",
        headers=auth_headers["equity_analyst"],
        json={
            "question": "What was Apple's revenue in 2024?",
            "filters": {"company": "Apple"},
        },
    )
    assert response.status_code == 422
    history = client.get("/research/history", headers=auth_headers["equity_analyst"])
    assert history.json()["total"] == 0
