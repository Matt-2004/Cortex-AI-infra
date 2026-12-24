"""Interaction and explicit feedback collection for evaluation and future fine-tuning."""

from __future__ import annotations

from collections import Counter
from typing import Any

from web_crawl.recommendation.schemas.response import FeedbackEvent
from web_crawl.recommendation.storage.repository import BaseRecommendationRepository


class FeedbackCollector:
    """Records clicks, impressions, ratings, bookings, purchases, and thumbs feedback."""

    def __init__(self, repository: BaseRecommendationRepository) -> None:
        self.repository = repository

    def record(self, event: FeedbackEvent) -> FeedbackEvent:
        """Validate and persist a feedback event."""
        return self.repository.save_feedback(event)

    def list_events(self, *, website_id: str | None = None) -> list[FeedbackEvent]:
        return self.repository.list_feedback(website_id=website_id)

    def summary(self, *, website_id: str | None = None) -> dict[str, Any]:
        events = self.list_events(website_id=website_id)
        by_type = Counter(ev.feedback_type.value for ev in events)
        return {
            "website_id": website_id,
            "total_events": len(events),
            "counts_by_type": dict(by_type),
        }
