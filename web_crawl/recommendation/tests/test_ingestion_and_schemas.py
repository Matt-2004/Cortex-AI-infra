"""Tests for Phase 1: universal entity normalization, SchemaRegistry, validation, dedup, and semantic text."""

from __future__ import annotations

import json
from pathlib import Path

from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig
from web_crawl.recommendation.ingestion.deduplicator import deduplicate_entities
from web_crawl.recommendation.ingestion.normalizer import normalize_payload_to_entities
from web_crawl.recommendation.ingestion.validator import validate_raw_entities
from web_crawl.recommendation.pipeline import RecommendationPipeline
from web_crawl.recommendation.schemas.registry import SchemaRegistry


def _make_fast_config(tmp_path: Path) -> RecommendationConfig:
    return RecommendationConfig(
        embedding=EmbeddingConfig(backend="hash", cache_path=tmp_path / "emb.sqlite"),
        reranker=RerankerConfig(backend="lexical"),
    )


def test_real_fitlab_processed_json_ingestion_and_incremental_dedup(tmp_path: Path) -> None:
    fitlab_path = Path(__file__).resolve().parents[2] / "output_courses_processed.json"
    assert fitlab_path.exists(), "Expected output_courses_processed.json from Crawl4AI verification"
    payload = json.loads(fitlab_path.read_text(encoding="utf-8"))

    pipeline = RecommendationPipeline(config=_make_fast_config(tmp_path))
    first = pipeline.ingest(payload, website_id="fitlab")

    assert first.website_id == "fitlab"
    assert first.entities_ingested == 12
    assert first.detected_entity_types == ["course"]
    assert first.embeddings_generated == 12
    assert first.embeddings_cached == 0

    entities = pipeline.repository.list_entities(website_id="fitlab")
    assert len(entities) == 12
    yoga = next(e for e in entities if "Morning Yoga Flow" in e.name)
    assert yoga.attributes["price"] == 59.0
    assert yoga.attributes["currency"] == "USD"
    assert yoga.attributes["difficulty"] == "beginner"
    assert yoga.attributes["provider"] == "Priya Anand"
    assert "Morning Yoga Flow" in yoga.semantic_text
    assert "6aae54dd" not in yoga.semantic_text  # Technical IDs excluded

    # Re-ingest identical payload -> stable IDs, 0 new embeddings generated, 12 unchanged
    second = pipeline.ingest(payload, website_id="fitlab")
    assert second.entities_ingested == 0
    assert second.entities_unchanged == 12
    assert second.embeddings_generated == 0
    assert second.embeddings_cached == 12


def test_heterogeneous_nested_json_and_dynamic_schema_registry() -> None:
    registry = SchemaRegistry()
    nested_payload = {
        "data": {
            "listings": [
                {
                    "id": "cw-1",
                    "name": "Quiet Focus Pod",
                    "description": "Soundproof solo desk pod with fiber internet.",
                    "entity_type": "coworking_pod",
                    "cost": "450 THB",
                    "city": "Bangkok",
                    "soundproof_db": 42,
                    "access_token": "secret_should_not_appear",
                },
                {
                    "id": "cw-2",
                    "name": "Team Studio Pod",
                    "description": "Four-person private workspace with whiteboard.",
                    "entity_type": "coworking_pod",
                    "cost": "1200 THB",
                    "city": "Bangkok",
                    "whiteboard": True,
                },
                {
                    # Noise nav record that must be rejected
                    "name": "Sign In",
                    "url": "/login",
                },
            ]
        }
    }

    raw, reg, _ = normalize_payload_to_entities(nested_payload, website_id="podhub", registry=registry)
    valid, skipped, _ = validate_raw_entities(raw)
    deduped, _ = deduplicate_entities(valid)

    assert len(deduped) == 2
    assert skipped >= 0
    # Single custom schema registered for coworking_pod (NOT per-item schemas!)
    pod_schema = reg.get_schema("coworking_pod")
    assert pod_schema is not None
    assert pod_schema.is_custom is True
    assert "soundproof_db" in pod_schema.attributes
    assert "whiteboard" in pod_schema.attributes

    pod1 = next(e for e in deduped if e.name == "Quiet Focus Pod")
    assert pod1.attributes["price"] == 450.0
    assert pod1.attributes["currency"] == "THB"
    assert pod1.attributes["location"] == "Bangkok"
    assert "access_token" not in pod1.attributes
    assert "secret_should_not_appear" not in pod1.semantic_text
    # Missing optional field is NOT fabricated
    assert "rating" not in pod1.attributes
    assert "whiteboard" not in pod1.attributes


def test_failed_crawl_payload_is_rejected_cleanly() -> None:
    raw, _, warnings = normalize_payload_to_entities(
        {"crawl_status": "http_error", "http_status": 404, "extracted_entities": []},
        website_id="broken",
    )
    assert raw == []
    assert any("non-success" in w for w in warnings)
