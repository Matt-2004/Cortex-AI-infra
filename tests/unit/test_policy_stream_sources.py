import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from llama_index.core.schema import TextNode

from app.core import config
from app.dependencies import get_website_ingestion_service
from app.main import create_app
from app.repositories import chunks
from app.services.chat import answer
from app.services.website_ingestion_service import WebsiteIngestionService
from website_ingestion.schemas import DocumentChunkRecord
from website_ingestion.storage import InMemoryIngestionStore

ORG = "00000000-0000-0000-0000-000000000001"
OTHER = "00000000-0000-0000-0000-000000000002"
PROSE = "Refund requests must be submitted within thirty days of purchase using the original receipt."


@pytest.mark.parametrize("uploads,websites", [(True, True), (False, True), (True, False)])
def test_policy_stream_scopes_merges_and_cites(monkeypatch, uploads, websites):
    store = InMemoryIngestionStore()
    vector = np.array([1.0, 0.0], dtype=np.float32)
    for site, tenant in [("shop", ORG), ("help", ORG), ("private", OTHER)]:
        if tenant == ORG and not websites:
            continue
        chunk = DocumentChunkRecord(
            chunk_id=site, document_id=site, website_id=site, tenant_id=tenant,
            document_type="policy", title=site, content=PROSE + "\nprint(secret)",
            source_url=f"https://{site}.example/refunds", content_hash=site,
        )
        store.replace_documents_and_chunks(
            website_id=site, tenant_id=tenant, documents=[], chunks=[chunk], embeddings={site: vector},
        )
    service = WebsiteIngestionService(
        recommendation_service=None, store=store,
        embedding_service=SimpleNamespace(embed_query=AsyncMock(return_value=vector)),
    )
    monkeypatch.setattr(config, "PG_DSN", "stub" if uploads else None)
    doc = TextNode(id_="upload", text=PROSE, metadata={"document_id": "upload", "title": "manual"})
    overview = AsyncMock(return_value=[{"title": "manual", "text": PROSE}])
    dense = AsyncMock(return_value=[(doc, 0.95)])
    monkeypatch.setattr(answer.knowledge_base, "overview", overview)
    monkeypatch.setattr(chunks, "dense_search", dense)
    monkeypatch.setattr(chunks, "sparse_search", AsyncMock(return_value=[(doc, 0.4)]))
    monkeypatch.setattr(answer, "embed_model", SimpleNamespace(aget_query_embedding=AsyncMock(return_value=[1, 0])))
    monkeypatch.setattr(answer, "is_about_assistant", AsyncMock(return_value=False))

    async def generate(messages):
        assert "print(secret)" not in messages[-1]["content"]
        assert "private" not in messages[-1]["content"]
        yield "Within thirty days."

    monkeypatch.setattr(answer, "stream_llm_text", generate)
    app = create_app()
    app.dependency_overrides[get_website_ingestion_service] = lambda: service
    client = TestClient(app)
    payload = {"organization_id": ORG, "question": "What is the refund policy?", "top_k": 3}
    assert client.post("/policy/stream", json=payload, headers={"X-Tenant-Id": OTHER}).status_code == 403
    response = client.post("/policy/stream", json=payload, headers={"X-Tenant-Id": ORG})
    assert response.status_code == 200
    events = response.text.strip().split("\n\n")
    assert [e.splitlines()[0] for e in events] == ["event: sources", "event: token", "event: done"]
    sources = json.loads(events[0].split("data: ", 1)[1])
    assert {s["document_id"] for s in sources} == (
        ({"upload"} if uploads else set()) | ({"shop", "help"} if websites else set())
    )
    for i, source in enumerate(sources, 1):
        assert source["n"] == i and source["text"] == PROSE
        if "website_id" in source:
            assert source["source_url"] == f"https://{source['website_id']}.example/refunds"
    if uploads:
        overview.assert_awaited_once_with(ORG)
        assert dense.await_args.args[0] == ORG
    else:
        overview.assert_not_awaited()
        dense.assert_not_awaited()
