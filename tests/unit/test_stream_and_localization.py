"""Unit tests for `/api/v1/ai/process/stream` (SSE), non-English recommendation localization,
rate-limit tiering, and GitHub Actions workflow validity.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
import yaml

from app.core import config as app_config
from app.core.rate_limit import SlidingWindowRateLimiter
from app.schemas.ai import AIProcessRequest
from app.services.ai_service import AIService, PolicyRAGPipelineHandler
from app.services.crawl_service import CrawlService
from app.services.intent_service import IntentService
from app.services.recommendation_service import RecommendationService
from app.services.website_ingestion_service import WebsiteIngestionService
from intent_classification.pipeline import IntentClassifierConfig, IntentClassifierPipeline
from web_crawl.recommendation.config import (
    EmbeddingConfig,
    RecommendationConfig,
    RerankerConfig,
    StorageConfig,
)
from web_crawl.recommendation.embeddings.encoder import BaseEmbeddingEncoder, CachedEmbeddingService
from web_crawl.recommendation.pipeline import RecommendationPipeline
from web_crawl.recommendation.storage.repository import InMemoryRepository
from website_ingestion.schemas import (
    DocumentChunkRecord,
    ExtractedDocument,
    JobStatus,
    WebsiteCapabilities,
    WebsiteRecord,
)
from website_ingestion.storage import InMemoryIngestionStore


def _parse_sse_stream(chunks: list[str]) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []
    for raw in chunks:
        ev = ""
        data_lines: list[str] = []
        for line in raw.splitlines():
            if line.startswith("event:"):
                ev = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if ev:
            events.append((ev, json.loads("\n".join(data_lines)) if data_lines else None))
    return events


class _FakeModel:
    labels = ["policy questions", "recommendation system", "agent"]
    is_loaded = True

    def __init__(self, probs: list[float]) -> None:
        self._probs = np.asarray(probs, dtype=np.float32)

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def predict_probs(self, text: str):
        return self._probs.copy(), 0.9

    def extract_penultimate(self, texts: list[str]):
        return np.ones((len(texts), 8), dtype=np.float32)


class _FakeVoyageSemantic:
    using_voyage = True
    voyage_model = "voyage-4"

    def __init__(self, probs: list[float], vec: np.ndarray) -> None:
        self.labels = ["policy questions", "recommendation system", "agent"]
        self._probs = np.asarray(probs, dtype=np.float32)
        self._vec = vec.astype(np.float32)

    def initialize(self) -> None:
        pass

    def score_with_vector(self, text: str):
        return self._probs.copy(), 0.72, self._vec.copy()

    def score(self, text: str):
        p, m, _ = self.score_with_vector(text)
        return p, m


class _NoopLLM:
    is_configured = False
    labels = ["policy questions", "recommendation system", "agent"]

    def resolve(self, ctx, fusion_res):
        return {
            "can_solve": False,
            "intent": None,
            "confidence": 0.2,
            "guidance_message": "Clarify please.",
            "error": "disabled",
        }


class _FixedVoyageEncoder(BaseEmbeddingEncoder):
    def __init__(self, dim: int = 8, *, orthogonal_query: bool = False) -> None:
        self.model_name = "voyage-4"
        self.model_version = f"voyage-4-d{dim}-v1"
        self.dimension = dim
        self._orthogonal_query = orthogonal_query

    def encode_batch(self, texts: list[str], *, input_type: str = "document") -> np.ndarray:
        out = []
        for _ in texts:
            v = np.zeros(self.dimension, dtype=np.float32)
            v[1 if (self._orthogonal_query and input_type == "query") else 0] = 1.0
            out.append(v)
        return np.vstack(out).astype(np.float32)


@pytest.mark.asyncio
async def test_process_stream_website_policy_streams_sources_and_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SSE /api/v1/ai/process/stream streams intent -> sources -> token -> done for website policies."""
    monkeypatch.setattr(app_config, "GROQ_LLM_MODEL_API_KEY", None)

    vec = np.zeros(8, dtype=np.float32)
    vec[0] = 1.0
    intent_pipe = IntentClassifierPipeline(
        config=IntentClassifierConfig(confidence_threshold=0.80, voyage_dim=8),
        model=_FakeModel([0.92, 0.04, 0.04]),
        semantic_matcher=_FakeVoyageSemantic([0.92, 0.04, 0.04], vec),
        llm_fallback=_NoopLLM(),
    )
    intent_pipe._loaded = True
    intent_svc = IntentService(pipeline=intent_pipe)

    class _SpySharedEmbeddings:
        model_name = "voyage-4"
        model_version = "voyage-4-d8-v1"
        dimension = 8
        embed_query_calls = 0

        async def embed_query(self, text: str, *, tenant_id: str | None = None):
            self.embed_query_calls += 1
            return vec

    store = InMemoryIngestionStore()
    now = datetime.now(timezone.utc).isoformat()
    store.upsert_website(
        WebsiteRecord(
            website_id="fitlab",
            tenant_id="tenant-1",
            root_url="https://fitlab.example",
            canonical_root_url="https://fitlab.example",
            domain="fitlab.example",
            status=JobStatus.READY,
            capabilities=WebsiteCapabilities(policy_question={"ready": True}),
            created_at=now,
            updated_at=now,
        )
    )
    store.replace_documents_and_chunks(
        website_id="fitlab",
        tenant_id="tenant-1",
        documents=[
            ExtractedDocument(
                document_id="d1",
                website_id="fitlab",
                tenant_id="tenant-1",
                document_type="refund_policy",
                title="Refund Policy",
                source_url="https://fitlab.example/refund",
                canonical_url="https://fitlab.example/refund",
                content_hash="h1",
                raw_text="Full refund within 14 days.",
                chunk_count=1,
            )
        ],
        chunks=[
            DocumentChunkRecord(
                chunk_id="c1",
                document_id="d1",
                website_id="fitlab",
                tenant_id="tenant-1",
                document_type="refund_policy",
                title="Refund Policy",
                section="Eligibility",
                content="Full refund within 14 days.",
                source_url="https://fitlab.example/refund",
                chunk_index=0,
                content_hash="h1",
                embedding_model_version="voyage-4-d8-v1",
            )
        ],
        embeddings={"c1": vec},
    )

    emb_spy = _SpySharedEmbeddings()
    web_svc = WebsiteIngestionService(
        recommendation_service=RecommendationService(),
        store=store,
        embedding_service=emb_spy,  # type: ignore[arg-type]
    )
    ai_svc = AIService(
        intent_service=intent_svc,
        crawl_service=CrawlService(),
        website_ingestion_service=web_svc,
    )

    chunks = [
        c
        async for c in ai_svc.process_stream(
            AIProcessRequest(message="What is your refund policy?", website_id="fitlab"),
            tenant_id="tenant-1",
        )
    ]
    events = _parse_sse_stream(chunks)
    event_names = [name for name, _ in events]
    assert event_names == ["intent", "sources", "token", "done"]
    assert "_query_vector" not in events[0][1]
    assert len(events[1][1]) == 1
    assert "14 days" in events[2][1]["text"]
    # Note: rule-based may short-circuit "refund policy", so embed_query_calls is 0 or 1
    assert emb_spy.embed_query_calls in (0, 1)


@pytest.mark.asyncio
async def test_process_stream_org_policy_and_recommendation() -> None:
    """SSE stream works for org-level policy RAG and recommendation results."""
    vec = np.zeros(8, dtype=np.float32)
    vec[0] = 1.0

    # 1. Org-level policy stream
    async def fake_stream(org_id, question, top_k, history, session_id=None, query_vector=None):
        yield f"event: sources\ndata: {json.dumps([{'n': 1, 'title': 'Terms'}])}\n\n"
        yield f"event: token\ndata: {json.dumps({'text': '30-day '})}\n\n"
        yield f"event: token\ndata: {json.dumps({'text': 'return window.'})}\n\n"
        yield "event: done\ndata: {}\n\n"

    pol_intent_pipe = IntentClassifierPipeline(
        config=IntentClassifierConfig(confidence_threshold=0.80, voyage_dim=8),
        model=_FakeModel([0.92, 0.04, 0.04]),
        semantic_matcher=_FakeVoyageSemantic([0.92, 0.04, 0.04], vec),
        llm_fallback=_NoopLLM(),
    )
    pol_intent_pipe._loaded = True
    ai_pol = AIService(
        intent_service=IntentService(pipeline=pol_intent_pipe),
        crawl_service=CrawlService(),
        handlers={"policy": PolicyRAGPipelineHandler(stream_fn=fake_stream)},
    )
    org_chunks = [
        c
        async for c in ai_pol.process_stream(
            AIProcessRequest(message="Can I return opened items?", organization_id=uuid4())
        )
    ]
    org_events = _parse_sse_stream(org_chunks)
    assert [n for n, _ in org_events] == ["intent", "sources", "token", "token", "done"]
    assert "".join(d["text"] for n, d in org_events if n == "token") == "30-day return window."

    # 2. Recommendation stream
    rec_intent_pipe = IntentClassifierPipeline(
        config=IntentClassifierConfig(confidence_threshold=0.80, voyage_dim=8),
        model=_FakeModel([0.04, 0.92, 0.04]),
        semantic_matcher=_FakeVoyageSemantic([0.04, 0.92, 0.04], vec),
        llm_fallback=_NoopLLM(),
    )
    rec_intent_pipe._loaded = True
    rec_pipe = RecommendationPipeline(
        RecommendationConfig(
            embedding=EmbeddingConfig(backend="hash", output_dimension=8, cache_path=None),
            reranker=RerankerConfig(enabled=False),
            storage=StorageConfig(backend="memory", embedding_dim=8),
        ),
        repository=InMemoryRepository(),
        embedding_service=CachedEmbeddingService(_FixedVoyageEncoder(dim=8)),
    )
    rec_svc = RecommendationService(pipeline=rec_pipe)
    await rec_svc.ingest(
        [{"entity_type": "course", "name": "Strength 101", "description": "Beginner strength course."}],
        website_id="fitlab",
    )
    ai_rec = AIService(
        intent_service=IntentService(pipeline=rec_intent_pipe),
        crawl_service=CrawlService(),
        recommendation_service=rec_svc,
    )
    rec_chunks = [
        c
        async for c in ai_rec.process_stream(
            AIProcessRequest(message="beginner strength course", website_id="fitlab")
        )
    ]
    rec_events = _parse_sse_stream(rec_chunks)
    assert [n for n, _ in rec_events] == ["intent", "result", "done"]
    assert rec_events[1][1]["status"] == "completed"
    assert rec_events[1][1]["pipeline"]["data"]["recommendations"][0]["name"] == "Strength 101"


@pytest.mark.asyncio
async def test_recommendation_non_english_localization_and_english_zero_overhead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """English queries skip Groq (0 calls); Thai queries localize explanations & empty states."""
    groq_calls = 0

    class _FakeCompletions:
        async def create(self, **kwargs):
            nonlocal groq_calls
            groq_calls += 1
            payload = {"explanations": {ent_id: "คอร์สออกกำลังกายสำหรับผู้เริ่มต้น ราคา $49"}}
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False)))]
            )

    fake_groq = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    monkeypatch.setattr(app_config, "GROQ_LLM_MODEL_API_KEY", "test-key")
    import app.core.clients as clients_mod

    monkeypatch.setattr(clients_mod, "groq_client", fake_groq)

    rec_pipe = RecommendationPipeline(
        RecommendationConfig(
            embedding=EmbeddingConfig(backend="hash", output_dimension=8, cache_path=None),
            reranker=RerankerConfig(enabled=False),
            storage=StorageConfig(backend="memory", embedding_dim=8),
        ),
        repository=InMemoryRepository(),
        embedding_service=CachedEmbeddingService(_FixedVoyageEncoder(dim=8)),
    )
    rec_svc = RecommendationService(pipeline=rec_pipe)
    await rec_svc.ingest(
        [
            {
                "entity_type": "course",
                "name": "Beginner Strength Training",
                "description": "8-week muscle building program.",
                "category": "Fitness",
                "price": {"amount": 49, "currency": "USD"},
            }
        ],
        website_id="fitlab",
    )
    ent_id = rec_pipe.repository.list_entities(website_id="fitlab")[0].id

    # English query -> 0 Groq calls
    en_res = await rec_svc.recommend("beginner strength training", website_id="fitlab", language="en")
    assert groq_calls == 0
    assert en_res["recommendations"][0]["name"] == "Beginner Strength Training"

    # Thai query -> 1 Groq call, keeps original English name/price, translates explanation to Thai
    th_res = await rec_svc.recommend("แนะนำคอร์สออกกำลังกายสำหรับมือใหม่", website_id="fitlab", language="th")
    assert groq_calls == 1
    assert th_res["recommendations"][0]["name"] == "Beginner Strength Training"
    assert th_res["recommendations"][0]["price"]["amount"] == 49
    assert "ผู้เริ่มต้น" in th_res["recommendations"][0]["explanation"]

    # Thai irrelevant query -> deterministic Thai empty message, 0 additional Groq calls
    empty_pipe = RecommendationPipeline(
        RecommendationConfig(
            embedding=EmbeddingConfig(backend="hash", output_dimension=8, cache_path=None),
            reranker=RerankerConfig(enabled=False),
            storage=StorageConfig(backend="memory", embedding_dim=8),
        ),
        repository=InMemoryRepository(),
        embedding_service=CachedEmbeddingService(_FixedVoyageEncoder(dim=8, orthogonal_query=True)),
    )
    empty_svc = RecommendationService(pipeline=empty_pipe)
    await empty_svc.ingest(
        [{"entity_type": "course", "name": "Beginner Strength", "description": "Workout program."}],
        website_id="fitlab",
    )
    th_empty = await empty_svc.recommend("สูตรทำเค้กช็อกโกแลต", website_id="fitlab", language="th")
    assert groq_calls == 1
    assert th_empty["recommendations"] == []
    assert "ไม่พบสินค้าหรือบริการ" in th_empty["message"]


def test_rate_limiter_and_github_actions_workflow() -> None:
    """`/api/v1/ai/process/stream` uses the AI rate-limit bucket and deploy workflow YAML is valid."""
    limiter = SlidingWindowRateLimiter(enabled=True, ai_limit=45)
    bucket = limiter.classify_route("POST", "/api/v1/ai/process/stream")
    assert bucket == ("ai", 45)

    wf_path = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "deploy-ec2.yml"
    assert wf_path.is_file()
    parsed = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert "jobs" in parsed
    assert "verify" in parsed["jobs"]
    assert "build-and-deploy" in parsed["jobs"]
