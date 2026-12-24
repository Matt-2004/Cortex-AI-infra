"""Unit tests for IntentClassifierPipeline and IntentService (label mapping, thresholds, fallback, errors)."""

from __future__ import annotations

import asyncio

import pytest

from app.core.errors import InferenceServiceError, ModelUnavailableError, ValidationServiceError
from app.repositories.cache import build_cache_service
from app.services.intent_service import IntentService
from intent_classification import (
    DEFAULT_LABELS,
    IntentClassifierConfig,
    IntentClassifierPipeline,
    inspect_keras_bundle,
    load_labels,
)
from tests.conftest import FakeRedisClient, StubIntentModel, StubLLMFallback, StubSemanticMatcher, repo_root


def test_trained_model_artifacts_and_exact_label_mapping() -> None:
    root = repo_root()
    model_path = root / "Intent_classifier" / "intent_classifier.keras"
    labels_path = root / "Intent_classifier" / "intent_labels.json"

    meta = inspect_keras_bundle(model_path)
    assert meta["has_weights"] is True
    assert meta["has_vocabulary"] is True
    assert meta["keras_version"] == "3.3.3"

    labels = load_labels(labels_path)
    assert labels == ["policy questions", "recommendation system", "agent"]
    assert labels == DEFAULT_LABELS


@pytest.mark.asyncio
async def test_intent_service_rule_short_circuit_and_multilingual_labels() -> None:
    model = StubIntentModel()
    sem = StubSemanticMatcher()
    llm = StubLLMFallback()
    pipeline = IntentClassifierPipeline(IntentClassifierConfig(), model=model, semantic_matcher=sem, llm_fallback=llm)
    pipeline.load()

    svc = IntentService(pipeline=pipeline)
    res_rec = await svc.classify("Can you recommend running shoes under $100?")
    assert res_rec["intent"] == "recommendation system"
    assert res_rec["canonical_intent"] == "recommendation"
    assert res_rec["stage"] == "rule_based"
    assert res_rec["fallback_used"] is False
    assert llm.calls == 0

    res_th = await svc.classify("ช่วยแนะนำหูฟังตัดเสียงรบกวนหน่อยครับ")
    assert res_th["intent"] == "recommendation system"
    assert res_th["language"] == "th"

    res_agent = await svc.classify("Please cancel order #99214 right away")
    assert res_agent["intent"] == "agent"
    assert res_agent["canonical_intent"] == "agentic"


@pytest.mark.asyncio
async def test_intent_service_confidence_threshold_triggers_llm_fallback() -> None:
    # Classifier & semantic disagree -> fused confidence < 0.85 -> triggers LLM fallback
    model = StubIntentModel(default_probs=[0.60, 0.30, 0.10])
    sem = StubSemanticMatcher(default_probs=[0.20, 0.65, 0.15])
    llm = StubLLMFallback(
        response={
            "can_solve": True,
            "intent": "policy questions",
            "confidence": 0.90,
            "guidance_message": None,
        }
    )
    pipeline = IntentClassifierPipeline(
        IntentClassifierConfig(confidence_threshold=0.85),
        model=model,
        semantic_matcher=sem,
        llm_fallback=llm,
    )
    pipeline.load()

    svc = IntentService(pipeline=pipeline)
    res = await svc.classify("ambiguous phrasing about shipping items back")
    assert res["intent"] == "policy questions"
    assert res["canonical_intent"] == "policy"
    assert res["stage"] == "llm_fallback"
    assert res["fallback_used"] is True
    assert llm.calls == 1


@pytest.mark.asyncio
async def test_intent_service_high_confidence_fusion_skips_llm_fallback() -> None:
    model = StubIntentModel(default_probs=[0.96, 0.02, 0.02])
    sem = StubSemanticMatcher(default_probs=[0.94, 0.03, 0.03])
    llm = StubLLMFallback()
    pipeline = IntentClassifierPipeline(
        IntentClassifierConfig(confidence_threshold=0.85),
        model=model,
        semantic_matcher=sem,
        llm_fallback=llm,
    )
    pipeline.load()

    svc = IntentService(pipeline=pipeline)
    res = await svc.classify("how many days before store credit runs out")
    assert res["intent"] == "policy questions"
    assert res["stage"] == "prediction_fusion"
    assert res["fallback_used"] is False
    assert res["confidence"] > 0.85
    assert llm.calls == 0


@pytest.mark.asyncio
async def test_intent_service_handles_unloaded_model_and_inference_error() -> None:
    model = StubIntentModel()
    sem = StubSemanticMatcher()
    pipeline = IntentClassifierPipeline(IntentClassifierConfig(), model=model, semantic_matcher=sem)
    # Not loaded -> ModelUnavailableError
    svc = IntentService(pipeline=pipeline)
    with pytest.raises(ModelUnavailableError):
        await svc.classify("What is your refund policy?")

    # Inference error -> InferenceServiceError
    failing_model = StubIntentModel(fail_on_predict=True)
    failing_pipeline = IntentClassifierPipeline(
        IntentClassifierConfig(),
        model=failing_model,
        semantic_matcher=sem,
    )
    failing_pipeline.load()
    svc_fail = IntentService(pipeline=failing_pipeline)
    with pytest.raises(InferenceServiceError):
        await svc_fail.classify("neutral query without hard rule")


@pytest.mark.asyncio
async def test_intent_service_validates_inputs_and_caches_with_dedup() -> None:
    model = StubIntentModel(default_probs=[0.95, 0.03, 0.02])
    sem = StubSemanticMatcher(default_probs=[0.95, 0.03, 0.02])
    pipeline = IntentClassifierPipeline(IntentClassifierConfig(), model=model, semantic_matcher=sem)
    pipeline.load()

    fake_redis = FakeRedisClient()
    cache = build_cache_service(redis_client=fake_redis, environment="test", jitter_ratio=0.0)
    svc = IntentService(pipeline=pipeline, cache=cache, max_text_length=100)

    with pytest.raises(ValidationServiceError):
        await svc.classify("   ")

    with pytest.raises(ValidationServiceError):
        await svc.classify("a" * 101)

    # Concurrent identical requests deduplicate & populate cache
    r1, r2 = await asyncio.gather(
        svc.classify("store credit expiration rules"),
        svc.classify("store credit expiration rules"),
    )
    assert r1["intent"] == "policy questions"
    assert r2["intent"] == "policy questions"
    assert model.predict_calls == 1

    # Next call hits Redis cache
    r3 = await svc.classify("store credit expiration rules")
    assert r3["cached"] is True
    assert model.predict_calls == 1

    # Bypass cache forces recomputation
    r4 = await svc.classify("store credit expiration rules", bypass_cache=True)
    assert r4["cached"] is False
    assert model.predict_calls == 2


@pytest.mark.asyncio
async def test_gibberish_guard_does_not_block_normal_phrases_and_allows_llm_fallback() -> None:
    from intent_classification import is_gibberish_or_non_text

    # Normal phrases whose stripped-space letters contain 6+ consonants across word boundaries
    for valid_phrase in (
        "strength training",
        "Recommend strength training courses for beginners",
        "health plan refund rules",
        "worth trying this strength program",
        "first strength class",
    ):
        assert is_gibberish_or_non_text(valid_phrase) is False, f"False gibberish on: {valid_phrase!r}"

    # Actual gibberish / non-text is still rejected
    for noise in ("asdfghjkl", "123456", "!!!", "aaaaaa", "zxcvbnm"):
        assert is_gibberish_or_non_text(noise) is True

    # Low-confidence query "strength training" MUST reach Stage 5 LLM fallback!
    model = StubIntentModel(default_probs=[0.06, 0.76, 0.18])
    sem = StubSemanticMatcher(default_probs=[0.06, 0.76, 0.18])
    llm = StubLLMFallback(
        response={
            "can_solve": True,
            "intent": "recommendation system",
            "confidence": 0.94,
            "guidance_message": None,
        }
    )
    pipeline = IntentClassifierPipeline(
        IntentClassifierConfig(confidence_threshold=0.85),
        model=model,
        semantic_matcher=sem,
        llm_fallback=llm,
    )
    pipeline.load()

    res = pipeline.classify("strength training courses")
    assert llm.calls == 1
    assert res["fallback_used"] is True
    assert res["stage"] == "llm_fallback"
    assert res["intent"] == "recommendation system"
    assert res["canonical_intent"] == "recommendation"
