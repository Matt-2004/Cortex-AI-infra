from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.core import config
from app.dependencies import get_website_ingestion_service
from app.main import create_app
from app.repositories import chunks
from app.services.website_ingestion_service import WebsiteIngestionService
from website_ingestion.storage import InMemoryIngestionStore


def test_organization_catalog_tracks_ingest_and_excludes_other_tenants(monkeypatch):
    org = "d2fd1e08-56b6-4bc1-9935-c93dc6acd939"
    other = "24eb4077-6011-42a5-9653-d6e1a11e09cc"
    service = WebsiteIngestionService(
        recommendation_service=None, store=InMemoryIngestionStore(), resolve_dns=False,
    )
    monkeypatch.setattr(service, "_schedule_job", lambda job, website: None)
    monkeypatch.setattr(config, "REQUIRE_TENANT_AUTH", False)
    app = create_app()
    app.dependency_overrides[get_website_ingestion_service] = lambda: service
    client = TestClient(app)
    url = "https://policies.example/"
    organization = {"X-Organization-Id": org}
    ingest = "/api/v1/websites/ingest"
    site = client.post(ingest, json={"url": url, "organization_id": org})
    assert site.status_code == 202
    other_site = client.post(ingest, headers={"X-Organization-Id": other}, json={"url": url})
    assert other_site.status_code == 202
    assert site.json()["website_id"] != other_site.json()["website_id"]
    assert client.post(ingest, headers=organization, json={"url": url, "organizationId": other}).status_code == 403

    document = {"document_id": "demo", "title": "Handbook"}
    monkeypatch.setattr(config, "PG_DSN", "stub")
    list_docs = AsyncMock(return_value=[document])
    monkeypatch.setattr(chunks, "list_documents", list_docs)
    listing = client.get("/documents", params={"organizationId": org}, headers=organization)
    assert listing.status_code == 200
    assert listing.json() == {
        "organization_id": org, "sources": [document],
        "websites": [{"website_id": site.json()["website_id"], "root_url": url, "status": "pending"}],
    }
    list_docs.assert_awaited_once_with(org)
    assert client.get("/documents", params={"organization_id": other}, headers=organization).status_code == 403

    monkeypatch.setattr(config, "PG_DSN", None)
    memory_listing = client.get("/documents", params={"organization_id": org}).json()
    assert memory_listing["sources"] == []
    assert memory_listing["websites"] == listing.json()["websites"]
    monkeypatch.setattr(config, "REQUIRE_TENANT_AUTH", True)
    assert client.post(ingest, json={"url": url, "organization_id": org}).status_code == 401
