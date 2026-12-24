"""Multilingual 5-stage intent classification package (extracted from Intent_classifier/intent_classifier.ipynb)."""

from .context import (
    CANONICAL_INTENT_MAP,
    DEFAULT_LABELS,
    LANGUAGE_NAMES,
    LANGUAGES,
    ConversationContext,
    detect_query_language,
    extract_history,
    resolve_context,
    to_canonical_intent,
)
from .llm_fallback import GroqLLMFallback, LLMFallbackError, build_prompt_guidance
from .model import InferenceError, KerasIntentModel, ModelLoadError, inspect_keras_bundle, load_labels
from .pipeline import DEFAULT_ARTIFACTS_DIR, IntentClassifierConfig, IntentClassifierPipeline
from .rules import is_gibberish_or_non_text, rule_based_detect
from .semantic import VoyageSemanticMatcher

__all__ = [
    "CANONICAL_INTENT_MAP",
    "DEFAULT_ARTIFACTS_DIR",
    "DEFAULT_LABELS",
    "GroqLLMFallback",
    "InferenceError",
    "IntentClassifierConfig",
    "IntentClassifierPipeline",
    "KerasIntentModel",
    "LANGUAGES",
    "LANGUAGE_NAMES",
    "LLMFallbackError",
    "ModelLoadError",
    "VoyageSemanticMatcher",
    "ConversationContext",
    "build_prompt_guidance",
    "detect_query_language",
    "extract_history",
    "inspect_keras_bundle",
    "is_gibberish_or_non_text",
    "load_labels",
    "resolve_context",
    "rule_based_detect",
    "to_canonical_intent",
]
