"""Tests for Phases 7-8: evaluation metrics, multi-domain benchmark, feedback labeling, and holdout splits."""

from __future__ import annotations

from pathlib import Path

import pytest

from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig
from web_crawl.recommendation.evaluation.benchmark import run_benchmark
from web_crawl.recommendation.evaluation.metrics import (
    catalog_coverage,
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from web_crawl.recommendation.schemas.entity import UniversalEntity
from web_crawl.recommendation.schemas.response import FeedbackEvent, FeedbackType
from web_crawl.recommendation.training.dataset_builder import (
    build_training_examples_from_feedback,
    feedback_to_relevance_label,
    split_by_domain_holdout,
    split_by_website_holdout,
)
from web_crawl.recommendation.training.negative_mining import mine_hard_negatives


def test_ir_metrics_accuracy() -> None:
    recs = ["a", "b", "c"]
    rel = {"b", "d"}
    assert precision_at_k(recs, rel, 3) == pytest.approx(1 / 3)
    assert recall_at_k(recs, rel, 3) == pytest.approx(0.5)
    assert mrr(recs, rel) == pytest.approx(0.5)
    assert hit_rate_at_k(recs, rel, 3) == 1.0
    assert 0.0 < ndcg_at_k(recs, rel, 3) < 1.0
    assert catalog_coverage([["a", "b"], ["b", "c"]], {"a", "b", "c", "d"}) == pytest.approx(0.75)


def test_conservative_feedback_labeling_hard_negatives_and_leakage_free_splits() -> None:
    e_pos = UniversalEntity(
        id="fitlab:course:1",
        website_id="fitlab",
        entity_type="course",
        name="Beginner Strength Training",
        semantic_text="Course: Beginner Strength Training. Difficulty: beginner.",
    )
    e_neg = UniversalEntity(
        id="fitlab:course:2",
        website_id="fitlab",
        entity_type="course",
        name="Advanced Yoga",
        semantic_text="Course: Advanced Yoga. Difficulty: advanced.",
    )
    e_hotel = UniversalEntity(
        id="siamstay:hotel:1",
        website_id="siamstay",
        entity_type="hotel",
        name="Bangkok River Hotel",
        semantic_text="Hotel: Bangkok River Hotel. Location: Bangkok.",
    )
    entities_map = {e.id: e for e in (e_pos, e_neg, e_hotel)}

    # Short click (< 15s) and unclicked impression MUST return None (not blindly positive/negative!)
    bounce_click = FeedbackEvent(
        website_id="fitlab", query="beginner strength", entity_id=e_pos.id, feedback_type=FeedbackType.CLICK, dwell_time_s=3.0
    )
    impression = FeedbackEvent(
        website_id="fitlab", query="beginner strength", entity_id=e_neg.id, feedback_type=FeedbackType.IMPRESSION
    )
    assert feedback_to_relevance_label(bounce_click) is None
    assert feedback_to_relevance_label(impression) is None

    events = [
        bounce_click,
        impression,
        FeedbackEvent(
            website_id="fitlab", query="beginner strength", entity_id=e_pos.id, feedback_type=FeedbackType.PURCHASE
        ),
        FeedbackEvent(
            website_id="fitlab", query="beginner strength", entity_id=e_neg.id, feedback_type=FeedbackType.THUMBS_DOWN
        ),
        FeedbackEvent(
            website_id="siamstay", query="hotel bangkok", entity_id=e_hotel.id, feedback_type=FeedbackType.BOOKING
        ),
    ]

    mined = mine_hard_negatives("hotel bangkok", positive_ids={e_hotel.id}, candidate_pool=list(entities_map.values()))
    assert e_hotel.id not in mined and len(mined) >= 1

    bi, ce = build_training_examples_from_feedback(
        events,
        entities_map,
        hard_negatives_by_query={"hotel bangkok": mined},
    )
    assert len(bi) == 3
    assert len(ce) == 3

    # Website holdout prevents leakage
    train_w, val_w = split_by_website_holdout(bi, holdout_websites={"siamstay"})
    assert all(ex.website_id == "fitlab" for ex in train_w)
    assert all(ex.website_id == "siamstay" for ex in val_w)

    # Domain holdout prevents entity-type leakage
    train_d, val_d = split_by_domain_holdout(ce, holdout_entity_types={"hotel"})
    assert all(ex.entity_type != "hotel" for ex in train_d)
    assert all(ex.entity_type == "hotel" for ex in val_d)


@pytest.mark.asyncio
async def test_multidomain_benchmark_runs_cleanly_with_zero_constraint_violations(tmp_path: Path) -> None:
    cfg = RecommendationConfig(
        embedding=EmbeddingConfig(backend="hash", cache_path=tmp_path / "bench.sqlite"),
        reranker=RerankerConfig(backend="lexical"),
    )
    report = await run_benchmark(
        config=cfg,
        fitlab_json_path=Path(__file__).resolve().parents[2] / "fixtures" / "fitlab_courses_processed.json",
    )
    assert report["total_indexed_entities"] >= 20
    assert set(report["websites_indexed"]) == {"bkk_eats", "fitlab", "siamstay", "workhub"}
    assert "coworking_pass" in report["entity_types_indexed"]

    for mode, stats in report["modes"].items():
        assert stats["constraint_violation_rate"] == 0.0, f"Mode {mode} violated strict constraints!"
        assert stats["empty_set_handling"] == "1/1"
        assert stats["hit_rate@3"] >= 0.75
