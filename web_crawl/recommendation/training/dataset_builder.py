"""Universal query-item training dataset builder with bias-aware labeling and leakage-safe splits."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from web_crawl.recommendation.schemas.entity import UniversalEntity
from web_crawl.recommendation.schemas.response import FeedbackEvent, FeedbackType


@dataclass(slots=True)
class BiEncoderExample:
    query: str
    positive: str
    negative: str
    website_id: str
    entity_type: str


@dataclass(slots=True)
class CrossEncoderExample:
    query: str
    item: str
    label: float  # 0.0 or 1.0 (or graded relevance in [0, 1])
    website_id: str
    entity_type: str


def feedback_to_relevance_label(
    event: FeedbackEvent,
    *,
    min_positive_dwell_s: float = 15.0,
) -> float | None:
    """Convert interaction events conservatively into relevance labels.

    - Never assumes every click is positive (requires sufficient dwell time).
    - Never assumes every unclicked impression is negative (returns None for impressions).
    """
    ft = event.feedback_type
    if ft in (FeedbackType.PURCHASE, FeedbackType.BOOKING, FeedbackType.THUMBS_UP):
        return 1.0
    if ft in (FeedbackType.THUMBS_DOWN, FeedbackType.DISMISS):
        return 0.0
    if ft == FeedbackType.RATING and event.rating_value is not None:
        if event.rating_value >= 4.0:
            return 1.0
        if event.rating_value <= 2.0:
            return 0.0
        return None  # Ambiguous middle rating excluded from binary supervision
    if ft == FeedbackType.CLICK:
        if event.dwell_time_s is not None and event.dwell_time_s >= min_positive_dwell_s:
            return 1.0
        return None  # Short/bounce click is NOT assumed positive
    return None  # Impressions are not automatically treated as negatives


def build_training_examples_from_feedback(
    events: Sequence[FeedbackEvent],
    entities_by_id: dict[str, UniversalEntity],
    *,
    min_positive_dwell_s: float = 15.0,
    hard_negatives_by_query: dict[str, list[str]] | None = None,
) -> tuple[list[BiEncoderExample], list[CrossEncoderExample]]:
    """Build universal bi-encoder triplets and cross-encoder pairs from semantic_text only."""
    # Group labeled events per (website_id, query)
    by_query: dict[tuple[str, str], dict[str, list[UniversalEntity]]] = {}

    for ev in events:
        ent = entities_by_id.get(ev.entity_id)
        if ent is None or not ent.semantic_text:
            continue
        label = feedback_to_relevance_label(ev, min_positive_dwell_s=min_positive_dwell_s)
        if label is None:
            continue
        bucket = by_query.setdefault((ev.website_id, ev.query), {"pos": [], "neg": []})
        if label >= 0.5:
            bucket["pos"].append(ent)
        else:
            bucket["neg"].append(ent)

    bi_examples: list[BiEncoderExample] = []
    ce_examples: list[CrossEncoderExample] = []

    for (website_id, query), bucket in by_query.items():
        positives = {e.id: e for e in bucket["pos"]}
        negatives = {e.id: e for e in bucket["neg"] if e.id not in positives}

        for pos_ent in positives.values():
            ce_examples.append(
                CrossEncoderExample(
                    query=query,
                    item=pos_ent.semantic_text,
                    label=1.0,
                    website_id=website_id,
                    entity_type=pos_ent.entity_type,
                )
            )
            neg_candidates = list(negatives.values())
            if not neg_candidates and hard_negatives_by_query:
                for neg_id in hard_negatives_by_query.get(query, []):
                    neg_ent = entities_by_id.get(neg_id)
                    if neg_ent and neg_ent.id not in positives:
                        neg_candidates.append(neg_ent)

            for neg_ent in neg_candidates[:3]:
                bi_examples.append(
                    BiEncoderExample(
                        query=query,
                        positive=pos_ent.semantic_text,
                        negative=neg_ent.semantic_text,
                        website_id=website_id,
                        entity_type=pos_ent.entity_type,
                    )
                )

        for neg_ent in negatives.values():
            ce_examples.append(
                CrossEncoderExample(
                    query=query,
                    item=neg_ent.semantic_text,
                    label=0.0,
                    website_id=website_id,
                    entity_type=neg_ent.entity_type,
                )
            )

    return bi_examples, ce_examples


def split_by_website_holdout(
    examples: Sequence[BiEncoderExample] | Sequence[CrossEncoderExample],
    holdout_websites: set[str],
) -> tuple[list, list]:
    """Prevent data leakage by splitting strictly on website_id boundaries."""
    train = [ex for ex in examples if ex.website_id not in holdout_websites]
    val = [ex for ex in examples if ex.website_id in holdout_websites]
    return train, val


def split_by_domain_holdout(
    examples: Sequence[BiEncoderExample] | Sequence[CrossEncoderExample],
    holdout_entity_types: set[str],
) -> tuple[list, list]:
    """Prevent domain leakage by holding out entire entity types for zero-shot evaluation."""
    train = [ex for ex in examples if ex.entity_type not in holdout_entity_types]
    val = [ex for ex in examples if ex.entity_type in holdout_entity_types]
    return train, val


def export_jsonl(examples: Sequence[BiEncoderExample] | Sequence[CrossEncoderExample], path: Path | str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")
    return out_path.resolve()
