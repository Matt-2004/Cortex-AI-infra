"""Three-category intent router integrating RecommendationPipeline while preserving Policy and Agentic pipelines."""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from web_crawl.recommendation.pipeline import RecommendationPipeline
from web_crawl.recommendation.schemas.query import IntentType

HandlerFn = Callable[[str, dict[str, Any]], Any | Awaitable[Any]]

_RECOMMENDATION_PATTERNS = re.compile(
    r"(?:\b(?:recommend|suggest|best\s+\w+|top\s+\d+|which\s+(?:course|product|hotel|restaurant|plan|service)|"
    r"looking\s+for\s+(?:a|an|some)|under\s+(?:\$|฿|\d)|budget|cheapest|highest\s+rated|compare\s+(?:courses|products|hotels|plans))\b|"
    r"แนะนำ|คอร์สไหน|สินค้าไหน|โรงแรมไหน|推荐|建议)",
    re.IGNORECASE,
)

_AGENTIC_PATTERNS = re.compile(
    r"(?:\b(?:book\s+(?:a|the|my)|enroll\s+me|register\s+me|cancel\s+(?:my|the)\s+(?:order|booking|subscription)|"
    r"update\s+my\s+account|create\s+a\s+ticket|schedule\s+a\s+call|send\s+an\s+email|place\s+an\s+order|buy\s+now)\b|"
    r"จอง|ยกเลิกการจอง|สมัครให้|预订|取消订单)",
    re.IGNORECASE,
)

_POLICY_PATTERNS = re.compile(
    r"(?:\b(?:policy|refund|return\s+policy|privacy|terms\s+of\s+service|warranty|cancellation\s+policy|"
    r"eligibility|compliance|guideline|sla|hours\s+of\s+operation|how\s+does\s+refund)\b|"
    r"นโยบาย|คืนเงิน|เงื่อนไข|政策|退款)",
    re.IGNORECASE,
)


def classify_intent(query: str) -> IntentType:
    """Lightweight deterministic 3-way intent classifier (policy | recommendation | agentic).

    Designed to be swapped or overridden with an existing production intent classifier.
    """
    text = (query or "").strip()
    if _AGENTIC_PATTERNS.search(text):
        return IntentType.AGENTIC
    if _POLICY_PATTERNS.search(text) and not _RECOMMENDATION_PATTERNS.search(text):
        return IntentType.POLICY
    if _RECOMMENDATION_PATTERNS.search(text):
        return IntentType.RECOMMENDATION
    return IntentType.POLICY


@dataclass(slots=True)
class IntentRouterResult:
    intent: IntentType
    pipeline_used: str
    payload: dict[str, Any] = field(default_factory=dict)


class IntentDispatcher:
    """Routes user queries to Policy, Recommendation, or Agentic pipelines without breaking existing flows."""

    def __init__(
        self,
        recommendation_pipeline: RecommendationPipeline,
        *,
        policy_handler: HandlerFn | None = None,
        agentic_handler: HandlerFn | None = None,
        classifier: Callable[[str], IntentType] | None = None,
    ) -> None:
        self.recommendation_pipeline = recommendation_pipeline
        self.policy_handler = policy_handler
        self.agentic_handler = agentic_handler
        self.classifier = classifier or classify_intent

    async def _invoke_handler(self, handler: HandlerFn, query: str, context: dict[str, Any]) -> Any:
        out = handler(query, context)
        if inspect.isawaitable(out):
            return await out
        return out

    async def route(
        self,
        query: str,
        *,
        intent_override: IntentType | None = None,
        website_id: str | None = None,
        top_k: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> IntentRouterResult:
        intent = intent_override or self.classifier(query)
        ctx = dict(context or {})
        if website_id is not None:
            ctx["website_id"] = website_id

        if intent == IntentType.RECOMMENDATION:
            rec_resp = await self.recommendation_pipeline.recommend(
                query,
                website_id=website_id,
                top_k=top_k,
            )
            return IntentRouterResult(
                intent=IntentType.RECOMMENDATION,
                pipeline_used="recommendation",
                payload=rec_resp.model_dump(mode="json"),
            )

        if intent == IntentType.POLICY:
            if self.policy_handler is not None:
                res = await self._invoke_handler(self.policy_handler, query, ctx)
                return IntentRouterResult(
                    intent=IntentType.POLICY,
                    pipeline_used="policy",
                    payload=res if isinstance(res, dict) else {"response": res},
                )
            return IntentRouterResult(
                intent=IntentType.POLICY,
                pipeline_used="policy",
                payload={"status": "delegated", "message": "Routed to policy QA pipeline (no custom handler attached)."},
            )

        # IntentType.AGENTIC
        if self.agentic_handler is not None:
            res = await self._invoke_handler(self.agentic_handler, query, ctx)
            return IntentRouterResult(
                intent=IntentType.AGENTIC,
                pipeline_used="agentic",
                payload=res if isinstance(res, dict) else {"response": res},
            )
        return IntentRouterResult(
            intent=IntentType.AGENTIC,
            pipeline_used="agentic",
            payload={"status": "delegated", "message": "Routed to agentic action pipeline (no custom handler attached)."},
        )
