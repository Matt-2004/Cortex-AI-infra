"""Batched multilingual cross-encoder reranker (BAAI/bge-reranker-v2-m3) with graceful fallback."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from web_crawl.recommendation.config import RerankerConfig
from web_crawl.recommendation.embeddings.encoder import resolve_device
from web_crawl.recommendation.retrieval.fusion import FusedCandidate
from web_crawl.recommendation.retrieval.sparse_retriever import tokenize_multilingual
from web_crawl.recommendation.schemas.entity import UniversalEntity

logger = logging.getLogger("recommendation.reranker")


@dataclass(slots=True)
class RerankedCandidate:
    entity: UniversalEntity
    fused: FusedCandidate
    raw_logit: float | None = None
    calibrated_score: float | None = None
    used_fallback: bool = False


def calibrate_logits(logits: list[float]) -> list[float]:
    """Calibrate raw cross-encoder logits into [0, 1] via z-score logistic scaling.

    Never treats raw cross-encoder logits directly as probabilities.
    """
    if not logits:
        return []
    if len(logits) == 1:
        # Bounded sigmoid for single candidate (informational relative score)
        x = max(-20.0, min(20.0, logits[0]))
        return [1.0 / (1.0 + math.exp(-x))]

    mean = sum(logits) / len(logits)
    var = sum((x - mean) ** 2 for x in logits) / len(logits)
    std = math.sqrt(var)
    if std < 1e-6:
        return [0.5 for _ in logits]

    calibrated: list[float] = []
    for x in logits:
        z = max(-8.0, min(8.0, (x - mean) / std))
        calibrated.append(1.0 / (1.0 + math.exp(-z)))
    return calibrated


def _lexical_cross_score(query: str, text: str) -> float:
    """Fast deterministic token + phrase interaction score for offline testing."""
    q_tokens = set(tokenize_multilingual(query))
    if not q_tokens:
        return 0.0
    d_tokens = set(tokenize_multilingual(text))
    overlap = len(q_tokens & d_tokens)
    coverage = overlap / len(q_tokens)
    phrase_bonus = 0.25 if query.lower().strip() in text.lower() else 0.0
    return coverage + phrase_bonus


class CrossEncoderReranker:
    """Batched cross-encoder reranker with retrieval-score fallback on failure."""

    def __init__(self, config: RerankerConfig) -> None:
        self.config = config
        self._model = None
        self._backend_active = "none"
        self.model_label: str | None = None

        if not config.enabled or config.backend == "none":
            return

        if config.backend == "lexical":
            self._backend_active = "lexical"
            self.model_label = "lexical-cross-fallback"
            return

        if config.backend in ("auto", "cross_encoder"):
            try:
                from sentence_transformers import CrossEncoder

                device = resolve_device(config.device)
                logger.info("Loading cross-encoder %s on device=%s", config.model_name, device)
                self._model = CrossEncoder(
                    config.model_name,
                    max_length=config.max_length,
                    device=device,
                )
                self._backend_active = "cross_encoder"
                self.model_label = config.model_name
            except Exception as exc:
                if config.backend == "cross_encoder":
                    raise
                logger.warning(
                    "Cross-encoder %s unavailable (%s); will fall back to retrieval scores.",
                    config.model_name,
                    exc,
                )
                self._backend_active = "fallback"
                self.model_label = "retrieval-fallback"

    @property
    def is_neural(self) -> bool:
        return self._backend_active == "cross_encoder" and self._model is not None

    def rerank(
        self,
        user_query: str,
        candidates: list[tuple[UniversalEntity, FusedCandidate]],
    ) -> tuple[list[RerankedCandidate], list[str]]:
        """Rerank already-filtered candidates using (user_query, entity.semantic_text) pairs."""
        warnings: list[str] = []
        if not candidates:
            return [], warnings

        bounded = candidates[: self.config.max_candidates]
        pairs = [(user_query, ent.semantic_text) for ent, _ in bounded]

        if self._backend_active == "cross_encoder" and self._model is not None:
            try:
                raw_scores = self._model.predict(
                    pairs,
                    batch_size=self.config.batch_size,
                    show_progress_bar=False,
                )
                logits = [float(s) for s in raw_scores]
                calibrated = calibrate_logits(logits)
                out = [
                    RerankedCandidate(
                        entity=ent,
                        fused=fused,
                        raw_logit=logits[i],
                        calibrated_score=calibrated[i],
                        used_fallback=False,
                    )
                    for i, (ent, fused) in enumerate(bounded)
                ]
                out.sort(key=lambda c: c.calibrated_score or 0.0, reverse=True)
                return out, warnings
            except Exception as exc:
                logger.warning("Cross-encoder inference failed; falling back to retrieval score: %s", exc)
                warnings.append(f"Cross-encoder inference failed ({exc}); fell back to retrieval ranking.")

        if self._backend_active == "lexical":
            raw_scores = [_lexical_cross_score(user_query, text) for _, text in pairs]
            calibrated = calibrate_logits(raw_scores)
            out = [
                RerankedCandidate(
                    entity=ent,
                    fused=fused,
                    raw_logit=raw_scores[i],
                    calibrated_score=calibrated[i],
                    used_fallback=False,
                )
                for i, (ent, fused) in enumerate(bounded)
            ]
            out.sort(key=lambda c: (c.calibrated_score or 0.0, c.fused.rrf_score), reverse=True)
            return out, warnings

        # Graceful retrieval-score fallback
        fallback_out = [
            RerankedCandidate(
                entity=ent,
                fused=fused,
                raw_logit=None,
                calibrated_score=None,
                used_fallback=True,
            )
            for ent, fused in bounded
        ]
        return fallback_out, warnings
