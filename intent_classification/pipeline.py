"""Full 5-stage cascading multilingual intent classification pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .context import (
    DEFAULT_LABELS,
    ConversationContext,
    resolve_context,
    to_canonical_intent,
)
from .llm_fallback import GroqLLMFallback, build_prompt_guidance
from .model import KerasIntentModel
from .rules import is_gibberish_or_non_text, rule_based_detect
from .semantic import VoyageSemanticMatcher

logger = logging.getLogger("cortex.intent.pipeline")

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = _REPO_ROOT / "Intent_classifier"


@dataclass(slots=True)
class IntentClassifierConfig:
    """Configuration for the 5-stage cascading intent classifier."""

    model_path: Path = field(default_factory=lambda: DEFAULT_ARTIFACTS_DIR / "intent_classifier.keras")
    labels_path: Path = field(default_factory=lambda: DEFAULT_ARTIFACTS_DIR / "intent_labels.json")
    training_csv_path: Path = field(default_factory=lambda: DEFAULT_ARTIFACTS_DIR / "training_data.csv")
    model_version: str = "intent-v1"
    config_version: str = "cfg-v1"
    device: str = "cpu"

    # Cascading pipeline hyperparameters (preserved from Intent_classifier/intent_classifier.ipynb)
    confidence_threshold: float = 0.80
    fusion_clf_weight: float = 0.45
    fusion_sem_weight: float = 0.55
    semantic_temp: float = 0.06
    semantic_top_k: int = 5
    semantic_relevance_floor: float = 0.40

    # Voyage AI semantic head + anchor embeddings
    voyage_api_key: str | None = None
    voyage_model: str = "voyage-4"
    voyage_dim: int = 512

    # Groq LLM fallback
    llm_fallback_enabled: bool = True
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-20b"
    llm_timeout_s: float = 20.0


class IntentClassifierPipeline:
    """Reusable, lifecycle-managed 5-stage multilingual intent classifier.

    Stages:
      1. Context resolution (ConversationContext / history / language detection)
      2. Rule-based detection (multilingual patterns + policy/conflict/noise guards)
      3. Prediction fusion (TensorFlow char n-gram classifier 0.45 + Voyage semantic 0.55)
      4. Confidence threshold gate (>= 0.80 -> return immediately)
      5. Groq LLM fallback (without thinking) -> resolve or return language-matched prompt guidance
    """

    def __init__(
        self,
        config: IntentClassifierConfig | None = None,
        *,
        model: Any | None = None,
        semantic_matcher: Any | None = None,
        llm_fallback: Any | None = None,
    ) -> None:
        self.config = config or IntentClassifierConfig()
        self.model = model or KerasIntentModel(
            model_path=self.config.model_path,
            labels_path=self.config.labels_path,
            device=self.config.device,
        )
        self.semantic_matcher = semantic_matcher or VoyageSemanticMatcher(
            labels=list(self.model.labels),
            training_csv_path=self.config.training_csv_path,
            voyage_api_key=self.config.voyage_api_key,
            voyage_model=self.config.voyage_model,
            voyage_dim=self.config.voyage_dim,
            semantic_temp=self.config.semantic_temp,
            semantic_top_k=self.config.semantic_top_k,
            local_embedder=self.model.extract_penultimate,
        )
        self.llm_fallback = llm_fallback or GroqLLMFallback(
            api_key=self.config.groq_api_key,
            model=self.config.groq_model,
            labels=list(self.model.labels),
            timeout_s=self.config.llm_timeout_s,
            enabled=self.config.llm_fallback_enabled,
        )
        self._loaded = False

    @property
    def labels(self) -> list[str]:
        return list(getattr(self.model, "labels", DEFAULT_LABELS))

    @property
    def is_loaded(self) -> bool:
        return bool(self._loaded and getattr(self.model, "is_loaded", False))

    @property
    def llm_fallback_configured(self) -> bool:
        return bool(getattr(self.llm_fallback, "is_configured", False))

    def load(self) -> None:
        """Load the trained Keras model and initialize semantic anchors once during startup."""
        self.model.load()
        self.semantic_matcher.labels = list(self.labels)
        self.llm_fallback.labels = list(self.labels)
        self.semantic_matcher.initialize()
        self._loaded = True

    def close(self) -> None:
        """Release model and cache resources on shutdown."""
        if hasattr(self.semantic_matcher, "close"):
            self.semantic_matcher.close()
        if hasattr(self.model, "unload"):
            self.model.unload()
        self._loaded = False

    def _prediction_fusion(self, ctx: dict[str, Any], rule_res: dict[str, Any]) -> dict[str, Any]:
        p_clf, known_ratio = self.model.predict_probs(ctx["resolved_query"])
        q_vec: np.ndarray | None = None
        if hasattr(self.semantic_matcher, "score_with_vector"):
            p_sem, max_sim, q_vec = self.semantic_matcher.score_with_vector(ctx["semantic_query"])
        else:
            p_sem, max_sim = self.semantic_matcher.score(ctx["semantic_query"])

        p_fused = (
            self.config.fusion_clf_weight * p_clf
            + self.config.fusion_sem_weight * p_sem
        )

        labels = self.labels
        if ctx["is_continuation"] and ctx["prior_intent"] in labels:
            prior_vec = np.zeros(len(labels), dtype=np.float32)
            prior_vec[labels.index(ctx["prior_intent"])] = 1.0
            p_fused = 0.92 * p_fused + 0.08 * prior_vec

        p_fused = p_fused / np.sum(p_fused)
        best_idx = int(np.argmax(p_fused))
        confidence = float(p_fused[best_idx])

        if rule_res["is_invalid_or_greeting"]:
            confidence = min(confidence, 0.20)
        elif rule_res["conflict"]:
            confidence *= 0.75

        using_voyage = bool(getattr(self.semantic_matcher, "using_voyage", False))
        if using_voyage and max_sim < self.config.semantic_relevance_floor:
            confidence *= max(0.0, max_sim / self.config.semantic_relevance_floor)

        return {
            "intent": labels[best_idx],
            "confidence": confidence,
            "fused_probs": p_fused,
            "clf_probs": p_clf,
            "sem_probs": p_sem,
            "max_similarity": max_sim,
            "known_ngram_ratio": known_ratio,
            "query_vector": q_vec if using_voyage else None,
            "query_vector_model": (
                getattr(self.semantic_matcher, "voyage_model", self.config.voyage_model)
                if (using_voyage and q_vec is not None)
                else None
            ),
        }

    def classify(
        self,
        query: str,
        context: Any = None,
        *,
        include_query_vector: bool = False,
    ) -> dict[str, Any]:
        """Run the full 5-stage cascading intent classifier on one query."""
        labels = self.labels
        ctx = resolve_context(query, context=context)

        if not ctx["raw_query"]:
            return {
                "intent": None,
                "canonical_intent": None,
                "confidence": 0.0,
                "stage": "clarification_needed",
                "message": build_prompt_guidance(ctx["language"]),
                "language": ctx["language"],
                "fallback_used": False,
                "model_version": self.config.model_version,
                "scores": None,
            }

        # Stage 2: Rule-based high-precision short-circuit (and out-of-domain guard)
        rule_res = rule_based_detect(ctx, labels=labels)
        if rule_res.get("is_out_of_domain"):
            return {
                "intent": None,
                "canonical_intent": None,
                "confidence": 0.0,
                "stage": "clarification_needed",
                "message": build_prompt_guidance(ctx["language"]),
                "language": ctx["language"],
                "fallback_used": False,
                "model_version": self.config.model_version,
                "scores": None,
            }
        if rule_res["matched"] and rule_res["confidence"] > self.config.confidence_threshold:
            if isinstance(context, ConversationContext):
                context.add_turn(ctx["raw_query"], rule_res["intent"])
            return {
                "intent": rule_res["intent"],
                "canonical_intent": to_canonical_intent(rule_res["intent"]),
                "confidence": round(float(rule_res["confidence"]), 4),
                "stage": "rule_based",
                "message": rule_res["intent"],
                "language": ctx["language"],
                "fallback_used": False,
                "model_version": self.config.model_version,
                "scores": None,
            }

        # Stage 3: Prediction fusion (TF char n-gram classifier + Voyage semantic head/anchors)
        fusion_res = self._prediction_fusion(ctx, rule_res)
        score_map = {
            lbl: round(float(prob), 4)
            for lbl, prob in zip(labels, fusion_res["fused_probs"])
        }
        vector_extras: dict[str, Any] = {}
        if include_query_vector and fusion_res.get("query_vector") is not None:
            vector_extras = {
                "_query_vector": fusion_res["query_vector"],
                "_query_vector_model": fusion_res.get("query_vector_model"),
            }

        # Stage 4: Confidence gate (>= threshold)
        if fusion_res["confidence"] >= self.config.confidence_threshold:
            if isinstance(context, ConversationContext):
                context.add_turn(ctx["raw_query"], fusion_res["intent"])
            return {
                "intent": fusion_res["intent"],
                "canonical_intent": to_canonical_intent(fusion_res["intent"]),
                "confidence": round(float(fusion_res["confidence"]), 4),
                "stage": "prediction_fusion",
                "message": fusion_res["intent"],
                "language": ctx["language"],
                "fallback_used": False,
                "model_version": self.config.model_version,
                "scores": score_map,
                **vector_extras,
            }

        # Guard gibberish/non-text before calling LLM
        if rule_res["is_invalid_or_greeting"] and is_gibberish_or_non_text(ctx["raw_query"]):
            return {
                "intent": None,
                "canonical_intent": None,
                "confidence": round(float(fusion_res["confidence"]), 4),
                "stage": "clarification_needed",
                "message": build_prompt_guidance(ctx["language"]),
                "language": ctx["language"],
                "fallback_used": False,
                "model_version": self.config.model_version,
                "scores": score_map,
            }

        # Stage 5: Groq LLM fallback (thinking disabled)
        llm_res = self.llm_fallback.resolve(ctx, fusion_res)
        if llm_res["can_solve"] and llm_res["intent"] in labels:
            if isinstance(context, ConversationContext):
                context.add_turn(ctx["raw_query"], llm_res["intent"])
            return {
                "intent": llm_res["intent"],
                "canonical_intent": to_canonical_intent(llm_res["intent"]),
                "confidence": round(float(llm_res["confidence"]), 4),
                "stage": "llm_fallback",
                "message": llm_res["intent"],
                "language": ctx["language"],
                "fallback_used": True,
                "model_version": self.config.model_version,
                "scores": score_map,
                **vector_extras,
            }

        llm_error = llm_res.get("error")
        transient_failure = bool(llm_error and llm_error != "disabled")
        return {
            "intent": None,
            "canonical_intent": None,
            "confidence": round(float(llm_res["confidence"]), 4),
            "stage": "clarification_needed",
            "message": llm_res["guidance_message"],
            "language": ctx["language"],
            "fallback_used": True,
            "transient_failure": transient_failure,
            "model_version": self.config.model_version,
            "scores": score_map,
        }
