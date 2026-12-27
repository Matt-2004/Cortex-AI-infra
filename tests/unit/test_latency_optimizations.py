"""Unit tests for the 3 `/api/v1/ai/process` latency optimizations:
1. Reusing the Voyage AI query vector from Intent Classification in Recommendation & Policy RAG.
2. Lowering `semantic_relevance_floor` (0.34) + domain-general semantic anchors to avoid unnecessary Groq fallback.
3. Combining `list_entities` + `vector_search` into 1 DB round-trip via `list_entities_with_vectors`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pytest

from app.schemas.ai import AIProcessRequest
from app.services.ai_service import AIService
from app.services.crawl_service import CrawlService
from app.services.intent_service import IntentService
from app.services.recommendation_service import RecommendationService
from app.services.website_ingestion_service import WebsiteIngestionService
from intent_classification.pipeline import IntentClassifierConfig, IntentClassifierPipeline
from intent_classification.rules import is_out_of_domain_request
from intent_classification.semantic import _CLASS_ANCHOR_DESCRIPTIONS, _INDIRECT_CLASS_ANCHORS
from web_crawl.recommendation.config import (
    EmbeddingConfig,
    RecommendationConfig,
    RerankerConfig,
    StorageConfig,
)
from web_crawl.recommendation.embeddings.encoder import BaseEmbeddingEncoder, CachedEmbeddingService
from web_crawl.recommendation.pipeline import RecommendationPipeline
from web_crawl.recommendation.storage.repository import (
    InMemoryRepository,
    PostgresRepository,
    _parse_pgvector_text,
)
from website_ingestion.schemas import (
    DocumentChunkRecord,
    ExtractedDocument,
    JobStatus,
    WebsiteCapabilities,
    WebsiteRecord,
)
from website_ingestion.storage import InMemoryIngestionStore


class _DummyIntentModel:
    labels = ["policy questions", "recommendation system", "agent"]
    is_loaded = True

    def __init__(self, probs: list[float]) -> None:
        self._probs = np.asarray(probs, dtype=np.float32)

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def predict_probs(self, text: str) -> tuple[np.ndarray, float]:
        return self._probs.copy(), 0.9

    def extract_penultimate(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 8), dtype=np.float32)


class _DummyVoyageSemanticMatcher:
    using_voyage = True
    voyage_model = "voyage-4"

    def __init__(self, probs: list[float], max_sim: float, vec: np.ndarray) -> None:
        self.labels = ["policy questions", "recommendation system", "agent"]
        self._probs = np.asarray(probs, dtype=np.float32)
        self._max_sim = max_sim
        self._vec = vec.astype(np.float32)

    def initialize(self) -> None:
        pass

    def score_with_vector(self, text: str) -> tuple[np.ndarray, float, np.ndarray | None]:
        return self._probs.copy(), self._max_sim, self._vec.copy()

    def score(self, text: str) -> tuple[np.ndarray, float]:
        p, m, _ = self.score_with_vector(text)
        return p, m


class _SpyLLMFallback:
    is_configured = True

    def __init__(self) -> None:
        self.labels = ["policy questions", "recommendation system", "agent"]
        self.calls = 0

    def resolve(self, ctx: dict[str, Any], fusion_res: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return {
            "can_solve": True,
            "intent": "recommendation system",
            "confidence": 0.90,
            "guidance_message": "",
            "error": None,
        }


class _CountingVoyageEncoder(BaseEmbeddingEncoder):
    """Spy encoder pretending to be `voyage-4` that counts query embedding calls."""

    def __init__(self, dim: int = 16) -> None:
        self.model_name = "voyage-4"
        self.model_version = f"voyage-4-d{dim}-v1"
        self.dimension = dim
        self.query_calls = 0
        self.doc_calls = 0

    def encode_batch(self, texts: list[str], *, input_type: str = "document") -> np.ndarray:
        if input_type == "query":
            self.query_calls += len(texts)
        else:
            self.doc_calls += len(texts)
        out = []
        for idx, _ in enumerate(texts):
            v = np.zeros(self.dimension, dtype=np.float32)
            v[idx % self.dimension] = 1.0
            out.append(v)
        return np.vstack(out).astype(np.float32)


class _SpyInMemoryRepository(InMemoryRepository):
    """Tracks calls to `list_entities`, `list_entities_with_vectors`, and `vector_search`."""

    def __init__(self, *, force_combined_none: bool = False) -> None:
        super().__init__()
        self.force_combined_none = force_combined_none
        self.list_entities_calls = 0
        self.list_with_vectors_calls = 0
        self.vector_search_calls = 0

    def list_entities(self, *, website_id=None, entity_type=None):
        self.list_entities_calls += 1
        return super().list_entities(website_id=website_id, entity_type=entity_type)

    def list_entities_with_vectors(
        self, *, website_id=None, entity_type=None, model_version=None, max_rows=2000
    ):
        self.list_with_vectors_calls += 1
        if self.force_combined_none:
            return None
        return super().list_entities_with_vectors(
            website_id=website_id,
            entity_type=entity_type,
            model_version=model_version,
            max_rows=max_rows,
        )

    def vector_search(
        self, query_vector, *, allowed_ids=None, website_id=None, model_version=None, top_k=50
    ):
        self.vector_search_calls += 1
        return super().vector_search(
            query_vector,
            allowed_ids=allowed_ids,
            website_id=website_id,
            model_version=model_version,
            top_k=top_k,
        )


def test_semantic_relevance_floor_and_domain_general_anchors() -> None:
    """Optimization #2: floor tuned to 0.40 and domain-general anchors avoid needless Groq fallback."""
    cfg = IntentClassifierConfig()
    assert cfg.semantic_relevance_floor == pytest.approx(0.40)

    rec_anchors = " ".join(
        _CLASS_ANCHOR_DESCRIPTIONS["recommendation system"]
        + _INDIRECT_CLASS_ANCHORS["recommendation system"]
    ).lower()
    assert "fitness" in rec_anchors
    assert "course" in rec_anchors
    assert "hotel" in rec_anchors

    # Simulate a domain-general query whose max_sim is 0.42 (below old 0.46, above new 0.40)
    q_vec = np.zeros(16, dtype=np.float32)
    q_vec[0] = 1.0
    llm_spy = _SpyLLMFallback()
    pipeline = IntentClassifierPipeline(
        config=IntentClassifierConfig(confidence_threshold=0.80, voyage_dim=16),
        model=_DummyIntentModel([0.05, 0.90, 0.05]),
        semantic_matcher=_DummyVoyageSemanticMatcher([0.05, 0.90, 0.05], max_sim=0.42, vec=q_vec),
        llm_fallback=llm_spy,
    )
    pipeline._loaded = True

    res = pipeline.classify("beginner strength training program")
    assert res["stage"] == "prediction_fusion"
    assert res["intent"] == "recommendation system"
    assert res["fallback_used"] is False
    assert llm_spy.calls == 0
    assert "_query_vector" not in res


def test_out_of_domain_code_requests_rejected_without_blocking_business_queries() -> None:
    """'give me python code' returns clarification_needed instead of 96% recommendation."""
    assert is_out_of_domain_request("give me python code") is True
    assert is_out_of_domain_request("write a javascript function to sort a list") is True
    assert is_out_of_domain_request("帮我写一段Python代码") is True
    assert is_out_of_domain_request("tell me a joke") is True

    # Legitimate business/catalog/policy queries containing 'python' or 'code' must NOT be blocked
    assert is_out_of_domain_request("best Python course online") is False
    assert is_out_of_domain_request("recommend a python book for beginners") is False
    assert is_out_of_domain_request("can I stack promo codes?") is False
    assert is_out_of_domain_request("dress code on Fridays?") is False

    q_vec = np.zeros(16, dtype=np.float32)
    q_vec[0] = 1.0
    llm_spy = _SpyLLMFallback()
    pipeline = IntentClassifierPipeline(
        config=IntentClassifierConfig(confidence_threshold=0.80, voyage_dim=16),
        model=_DummyIntentModel([0.01, 0.98, 0.01]),
        semantic_matcher=_DummyVoyageSemanticMatcher([0.01, 0.98, 0.01], max_sim=0.60, vec=q_vec),
        llm_fallback=llm_spy,
    )
    pipeline._loaded = True

    res = pipeline.classify("give me python code")
    assert res["intent"] is None
    assert res["canonical_intent"] is None
    assert res["stage"] == "clarification_needed"
    assert res["confidence"] == 0.0
    assert llm_spy.calls == 0


@pytest.mark.asyncio
async def test_recommendation_returns_empty_for_irrelevant_query() -> None:
    """RecommendationPipeline refuses to return irrelevant items when sparse=0 and dense < min_dense_score."""

    class _OrthogonalVoyageEncoder(BaseEmbeddingEncoder):
        model_name = "voyage-4"
        model_version = "voyage-4-d8-v1"
        dimension = 8

        def encode_batch(self, texts: list[str], *, input_type: str = "document") -> np.ndarray:
            out = []
            for _ in texts:
                v = np.zeros(self.dimension, dtype=np.float32)
                # Documents live on dim 0; unrelated queries live on dim 1 (cosine = 0.0)
                v[1 if input_type == "query" else 0] = 1.0
                out.append(v)
            return np.vstack(out).astype(np.float32)

    pipeline = RecommendationPipeline(
        RecommendationConfig(
            embedding=EmbeddingConfig(backend="hash", output_dimension=8, cache_path=None),
            reranker=RerankerConfig(enabled=False),
            storage=StorageConfig(backend="memory", embedding_dim=8),
        ),
        repository=InMemoryRepository(),
        embedding_service=CachedEmbeddingService(_OrthogonalVoyageEncoder()),
    )
    pipeline.ingest(
        [
            {
                "entity_type": "course",
                "name": "Beginner Strength Training",
                "description": "A program to make you stronger and give you confidence to build muscle.",
                "category": "Fitness",
                "price": {"amount": 49, "currency": "USD"},
            }
        ],
        website_id="fitlab",
    )

    # Even with shared stop words ("give", "me", "to", "make", "a"), unrelated queries must return empty
    resp = await pipeline.recommend("give me reciepe to make a cake", website_id="fitlab")
    assert resp.recommendations == []
    assert resp.message is not None and "couldn't find any relevant items" in resp.message


@pytest.mark.asyncio
async def test_ai_process_reuses_voyage_vector_for_recommendation_and_never_leaks_it() -> None:
    """Optimization #1: /api/v1/ai/process reuses Intent's Voyage query vector (0 extra embed_query calls)."""
    dim = 16
    q_vec = np.zeros(dim, dtype=np.float32)
    q_vec[0] = 1.0

    intent_pipeline = IntentClassifierPipeline(
        config=IntentClassifierConfig(confidence_threshold=0.80, voyage_dim=dim),
        model=_DummyIntentModel([0.05, 0.90, 0.05]),
        semantic_matcher=_DummyVoyageSemanticMatcher([0.05, 0.90, 0.05], max_sim=0.55, vec=q_vec),
        llm_fallback=_SpyLLMFallback(),
    )
    intent_pipeline._loaded = True
    intent_service = IntentService(pipeline=intent_pipeline)

    # Public IntentService.classify() must never expose _query_vector
    public_intent = await intent_service.classify("beginner strength training program")
    assert "_query_vector" not in public_intent
    assert "_query_vector_model" not in public_intent

    encoder = _CountingVoyageEncoder(dim=dim)
    repo = _SpyInMemoryRepository()
    rec_pipeline = RecommendationPipeline(
        RecommendationConfig(
            embedding=EmbeddingConfig(backend="hash", output_dimension=dim, cache_path=None),
            reranker=RerankerConfig(enabled=False),
            storage=StorageConfig(backend="memory", embedding_dim=dim),
        ),
        repository=repo,
        embedding_service=CachedEmbeddingService(encoder),
    )
    rec_service = RecommendationService(pipeline=rec_pipeline)
    await rec_service.ingest(
        [
            {
                "entity_type": "course",
                "name": "Beginner Strength Training",
                "description": "8-week muscle building course for beginners.",
                "category": "Strength Training",
                "price": {"amount": 49, "currency": "USD"},
            },
            {
                "entity_type": "course",
                "name": "Advanced Yoga Mobility",
                "description": "Deep flexibility sessions.",
                "category": "Yoga",
                "price": {"amount": 79, "currency": "USD"},
            },
        ],
        website_id="fitlab",
    )
    assert encoder.query_calls == 0

    ai_service = AIService(
        intent_service=intent_service,
        crawl_service=CrawlService(),
        recommendation_service=rec_service,
    )

    # Reset repo counters before recommendation request
    repo.list_entities_calls = 0
    repo.list_with_vectors_calls = 0
    repo.vector_search_calls = 0

    result = await ai_service.process(
        AIProcessRequest(message="beginner strength training program", website_id="fitlab")
    )
    assert result["status"] == "completed"
    assert result["pipeline"]["pipeline"] == "recommendation_pipeline"
    assert len(result["pipeline"]["data"]["recommendations"]) >= 1
    assert result["pipeline"]["data"]["recommendations"][0]["name"] == "Beginner Strength Training"

    # Optimization #1 verified: 0 extra query embeddings computed!
    assert encoder.query_calls == 0
    # Internal vector must NEVER leak into the response payload
    assert "_query_vector" not in result["intent"]
    assert "_query_vector_model" not in result["intent"]

    # Optimization #3 verified: 1 combined fetch, 0 extra vector_search DB calls!
    assert repo.list_with_vectors_calls == 1
    assert repo.vector_search_calls == 0


@pytest.mark.asyncio
async def test_website_policy_retrieval_reuses_query_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    """Optimization #1: WebsiteIngestionService.retrieve_website_policy skips embed_query when vector matches."""
    from app.core import config as app_config

    monkeypatch.setattr(app_config, "GROQ_LLM_MODEL_API_KEY", None)

    class _SpySharedEmbeddings:
        model_name = "voyage-4"
        model_version = "voyage-4-d8-v1"
        dimension = 8
        embed_query_calls = 0

        async def embed_query(self, text: str, *, tenant_id: str | None = None) -> np.ndarray:
            self.embed_query_calls += 1
            v = np.zeros(8, dtype=np.float32)
            v[0] = 1.0
            return v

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
    vec = np.zeros(8, dtype=np.float32)
    vec[0] = 1.0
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
                raw_text="Full refund within 14 days of course purchase.",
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
                content="Full refund within 14 days of course purchase.",
                source_url="https://fitlab.example/refund",
                chunk_index=0,
                content_hash="h1",
                embedding_model_version="voyage-4-d8-v1",
            )
        ],
        embeddings={"c1": vec},
    )

    emb_spy = _SpySharedEmbeddings()
    svc = WebsiteIngestionService(
        recommendation_service=RecommendationService(),
        store=store,
        embedding_service=emb_spy,  # type: ignore[arg-type]
    )

    # Matching model + dim -> reuses vector (0 embed_query calls)
    res = await svc.retrieve_website_policy(
        "fitlab",
        tenant_id="tenant-1",
        question="What is the refund policy?",
        query_vector=vec,
        query_vector_model="voyage-4",
    )
    assert emb_spy.embed_query_calls == 0
    assert len(res["sources"]) == 1
    assert "14 days" in res["sources"][0]["text"]

    # Mismatched model -> safely falls back to embed_query
    await svc.retrieve_website_policy(
        "fitlab",
        tenant_id="tenant-1",
        question="What is the refund policy?",
        query_vector=vec,
        query_vector_model="other-model",
    )
    assert emb_spy.embed_query_calls == 1


@pytest.mark.asyncio
async def test_recommendation_pipeline_falls_back_when_catalog_exceeds_single_query_limit() -> None:
    """Optimization #3 fallback: when list_entities_with_vectors returns None, falls back to vector_search."""
    dim = 16
    encoder = _CountingVoyageEncoder(dim=dim)
    repo = _SpyInMemoryRepository(force_combined_none=True)
    pipeline = RecommendationPipeline(
        RecommendationConfig(
            embedding=EmbeddingConfig(backend="hash", output_dimension=dim, cache_path=None),
            reranker=RerankerConfig(enabled=False),
            storage=StorageConfig(backend="memory", embedding_dim=dim),
        ),
        repository=repo,
        embedding_service=CachedEmbeddingService(encoder),
    )
    pipeline.ingest(
        [
            {
                "entity_type": "product",
                "name": "TrailMax Running Shoes",
                "description": "Lightweight cushioned running shoes.",
                "category": "Footwear",
                "price": {"amount": 89, "currency": "USD"},
            }
        ],
        website_id="shop",
    )
    repo.list_entities_calls = 0
    repo.list_with_vectors_calls = 0
    repo.vector_search_calls = 0

    resp = await pipeline.recommend("running shoes", website_id="shop", retrieval_mode="dense_only")
    assert len(resp.recommendations) == 1
    assert repo.list_with_vectors_calls == 1
    assert repo.list_entities_calls == 1
    assert repo.vector_search_calls == 1


def test_postgres_repository_list_entities_with_vectors_single_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """Optimization #3 Postgres path: parses pgvector text in 1 SELECT and honors max_rows."""
    assert np.allclose(_parse_pgvector_text("[0.6,0.8]"), np.array([0.6, 0.8], dtype=np.float32))
    assert _parse_pgvector_text(None) is None

    now = datetime.now(timezone.utc)
    fake_rows = [
        (
            "ent-1",
            "fitlab",
            "course",
            "Strength 101",
            "Beginner course",
            "Fitness",
            ["beginner"],
            {"price": 49},
            [],
            "Strength 101 Beginner course",
            "https://fitlab.example/c1",
            [],
            {},
            "hash1",
            "v1",
            now,
            "[0.6,0.8]",
            "voyage-4-d2-v1",
        ),
        (
            "ent-2",
            "fitlab",
            "course",
            "Old Model Course",
            "Old embedding",
            "Fitness",
            [],
            {},
            [],
            "Old Model Course",
            "https://fitlab.example/c2",
            [],
            {},
            "hash2",
            "v1",
            now,
            "[1.0,0.0]",
            "old-model-v0",
        ),
    ]

    executed_sql: list[str] = []

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params: Any = None) -> None:
            executed_sql.append(sql)

        def fetchall(self):
            return list(fake_rows)

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _FakeCursor()

    pg_repo = PostgresRepository(dsn="postgresql://fake/db", embedding_dim=2)
    monkeypatch.setattr(pg_repo, "_connect", lambda: _FakeConn())

    res = pg_repo.list_entities_with_vectors(
        website_id="fitlab",
        model_version="voyage-4-d2-v1",
        max_rows=10,
    )
    assert res is not None
    entities, vectors = res
    assert len(executed_sql) == 1
    assert "embedding::text" in executed_sql[0]
    assert len(entities) == 2
    # Only the matching model_version vector is loaded
    assert set(vectors.keys()) == {"ent-1"}
    assert np.allclose(vectors["ent-1"], np.array([0.6, 0.8], dtype=np.float32))

    # Exceeding max_rows returns None to trigger HNSW vector_search fallback
    assert (
        pg_repo.list_entities_with_vectors(website_id="fitlab", max_rows=1)
        is None
    )
