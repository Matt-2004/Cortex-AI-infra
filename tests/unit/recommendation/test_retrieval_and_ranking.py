"""Tests for Phases 2, 4, 5: embedding cache, dense/sparse retrieval, RRF, reranker fallback, and ranker."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from web_crawl.recommendation.config import EmbeddingConfig, RankingWeights, RerankerConfig
from web_crawl.recommendation.embeddings.cache import EmbeddingCache
from web_crawl.recommendation.embeddings.encoder import (
    CachedEmbeddingService,
    HashEmbeddingEncoder,
    VoyageEmbeddingEncoder,
)
from web_crawl.recommendation.ranking.cross_encoder import CrossEncoderReranker, RerankedCandidate, calibrate_logits
from web_crawl.recommendation.ranking.ranker import FinalRanker
from web_crawl.recommendation.retrieval.fusion import FusedCandidate, reciprocal_rank_fusion
from web_crawl.recommendation.schemas.entity import UniversalEntity
from web_crawl.recommendation.schemas.query import StructuredQuery


def test_embedding_cache_persists_to_sqlite_and_avoids_recomputation(tmp_path: Path) -> None:
    db_path = tmp_path / "cache.sqlite"
    encoder = HashEmbeddingEncoder(dimension=64)
    svc1 = CachedEmbeddingService(encoder, EmbeddingCache(db_path))

    mat1, gen1, hit1 = svc1.embed_texts(["Course: Yoga Flow", "Course: Strength Primer"], ["h1", "h2"])
    assert mat1.shape == (2, 64)
    assert gen1 == 2 and hit1 == 0

    # New service instance pointing at the same SQLite cache hits disk without regenerating
    svc2 = CachedEmbeddingService(encoder, EmbeddingCache(db_path))
    mat2, gen2, hit2 = svc2.embed_texts(["Course: Yoga Flow", "Course: Strength Primer"], ["h1", "h2"])
    assert gen2 == 0 and hit2 == 2
    assert (mat1 == mat2).all()


def test_rrf_fusion_boosts_items_retrieved_by_both_channels() -> None:
    dense = [("e_both", 0.9), ("e_dense", 0.85)]
    sparse = [("e_sparse", 8.0), ("e_both", 7.5)]
    fused = reciprocal_rank_fusion(dense, sparse, rrf_k=60, top_k=5)
    assert fused[0].entity_id == "e_both"
    assert fused[0].dense_rank == 1
    assert fused[0].sparse_rank == 2


def test_cross_encoder_calibration_and_failure_fallback() -> None:
    calibrated = calibrate_logits([-4.0, 0.0, 6.0])
    assert all(0.0 < s < 1.0 for s in calibrated)
    assert calibrated[0] < calibrated[1] < calibrated[2]

    # Simulate model failure -> must gracefully fall back to retrieval ranking
    reranker = CrossEncoderReranker(RerankerConfig(enabled=True, backend="none"))
    ent = UniversalEntity(
        id="e1",
        website_id="w1",
        entity_type="course",
        name="Yoga",
        semantic_text="Course: Yoga",
    )
    out, warnings = reranker.rerank("yoga", [(ent, FusedCandidate(entity_id="e1", rrf_score=0.03))])
    assert len(out) == 1
    assert out[0].used_fallback is True
    assert warnings == []


def test_final_ranker_does_not_penalize_missing_optional_attributes() -> None:
    ranker = FinalRanker(RankingWeights())
    query = StructuredQuery(raw_query="strength course", top_k=2)

    # Identical semantic/cross-encoder relevance, but ent_minimal has NO rating/popularity/freshness
    ent_minimal = UniversalEntity(
        id="e_min",
        website_id="w1",
        entity_type="course",
        name="Minimal Strength Course",
        attributes={},
        semantic_text="Course: Minimal Strength Course",
    )
    ent_low_rated = UniversalEntity(
        id="e_low",
        website_id="w1",
        entity_type="course",
        name="Poorly Rated Strength Course",
        attributes={"rating": 2.0, "review_count": 20},
        semantic_text="Course: Poorly Rated Strength Course",
    )

    cands = [
        RerankedCandidate(entity=ent_minimal, fused=FusedCandidate(entity_id="e_min", rrf_score=0.05), calibrated_score=0.8),
        RerankedCandidate(entity=ent_low_rated, fused=FusedCandidate(entity_id="e_low", rrf_score=0.05), calibrated_score=0.8),
    ]
    ranked = ranker.rank(cands, query)
    # Minimal entity (missing rating) must NOT be penalized below a low-rated entity!
    assert ranked[0].entity.id == "e_min"
    assert "rating" not in ranked[0].signal_scores
    assert "rating" in ranked[1].signal_scores


def test_voyage4_encoder_sends_document_and_query_input_types_and_caches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads: list[dict] = []

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            n = len(self._payload["input"])
            dim = self._payload["output_dimension"]
            tag = 1.0 if self._payload["input_type"] == "query" else 2.0
            return {
                "data": [
                    {"index": i, "embedding": [tag + i] + [0.0] * (dim - 1)}
                    for i in range(n)
                ]
            }

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, headers: dict, json: dict):  # noqa: A002
            assert headers["Authorization"] == "Bearer test-voyage-key"
            captured_payloads.append(json)
            return _FakeResp(json)

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    cfg = EmbeddingConfig(
        model_name="voyage-4",
        model_version="voyage-4-d512-v1",
        backend="voyage",
        output_dimension=512,
        voyage_api_key="test-voyage-key",
        cache_path=tmp_path / "voyage_cache.sqlite",
    )
    assert cfg.model_name == "voyage-4"
    assert RerankerConfig().model_name == "BAAI/bge-reranker-v2-m3"

    svc = CachedEmbeddingService(VoyageEmbeddingEncoder(cfg), EmbeddingCache(cfg.cache_path))
    doc_mat, gen_d, hit_d = svc.embed_texts(["Course: Strength Primer"], ["doc_h1"])
    assert doc_mat.shape == (1, 512)
    assert gen_d == 1 and hit_d == 0
    assert captured_payloads[0]["model"] == "voyage-4"
    assert captured_payloads[0]["output_dimension"] == 512
    assert captured_payloads[0]["input_type"] == "document"

    # Query call uses input_type="query" and does not collide with document cache
    q_vec = svc.embed_query("Course: Strength Primer")
    assert q_vec.shape == (512,)
    assert captured_payloads[1]["input_type"] == "query"

    # Repeat document call hits cache (no extra HTTP request)
    _, gen_d2, hit_d2 = svc.embed_texts(["Course: Strength Primer"], ["doc_h1"])
    assert gen_d2 == 0 and hit_d2 == 1
    assert len(captured_payloads) == 2
