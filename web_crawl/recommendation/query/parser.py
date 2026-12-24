"""Multilingual natural-language query parser (deterministic-first + optional structured LLM)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from web_crawl.recommendation.config import LLMConfig
from web_crawl.recommendation.schemas.query import (
    FilterOperator,
    IntentType,
    MetadataFilter,
    SortPreference,
    StructuredQuery,
)
from web_crawl.recommendation.schemas.registry import SchemaRegistry

logger = logging.getLogger("recommendation.query")

_CURRENCY_MAP = {
    "$": "USD",
    "usd": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "美元": "USD",
    "฿": "THB",
    "thb": "THB",
    "baht": "THB",
    "บาท": "THB",
    "泰铢": "THB",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
    "¥": "JPY",
    "jpy": "JPY",
    "yen": "JPY",
    "₹": "INR",
    "inr": "INR",
    "sgd": "SGD",
    "aud": "AUD",
}

_CURRENCY_TOKEN_PATTERN = r"(?:\$|฿|€|£|¥|₹|USD|THB|EUR|GBP|JPY|INR|SGD|AUD|dollars?|baht|euros?|pounds?|บาท|泰铢|美元)"
_NUM_PATTERN = r"(\d[\d,]*(?:\.\d{1,2})?)"

# Strict upper-bound price: "under 2,000 baht", "below $50", "<= 60 USD", "ไม่เกิน 2000 บาท", "低于50美元"
_PRICE_LTE_PATTERNS = [
    re.compile(
        rf"(?:under|below|less\s+than|at\s+most|max(?:imum)?|up\s+to|within|<=?|ไม่เกิน|ต่ำกว่า|งบไม่เกิน|不超过|低于)\s*"
        rf"(?P<cur1>{_CURRENCY_TOKEN_PATTERN})?\s*(?P<num>{_NUM_PATTERN})\s*(?P<cur2>{_CURRENCY_TOKEN_PATTERN})?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?P<cur1>{_CURRENCY_TOKEN_PATTERN})?\s*(?P<num>{_NUM_PATTERN})\s*(?P<cur2>{_CURRENCY_TOKEN_PATTERN})\s*(?:or\s+less|or\s+under|以下|ลงมา)",
        re.IGNORECASE,
    ),
]

# Strict lower-bound price: "over $50", "at least 1000 baht", ">= $40"
_PRICE_GTE_RE = re.compile(
    rf"(?:over|above|more\s+than|at\s+least|min(?:imum)?|>=?|มากกว่า|อย่างน้อย|超过|至少)\s*"
    rf"(?P<cur1>{_CURRENCY_TOKEN_PATTERN})?\s*(?P<num>{_NUM_PATTERN})\s*(?P<cur2>{_CURRENCY_TOKEN_PATTERN})?",
    re.IGNORECASE,
)

# Strict price range: "between $40 and $80", "between 1000 and 2000 baht"
_PRICE_RANGE_RE = re.compile(
    rf"between\s+(?P<cur1>{_CURRENCY_TOKEN_PATTERN})?\s*(?P<low>{_NUM_PATTERN})\s*(?P<cur2>{_CURRENCY_TOKEN_PATTERN})?\s*"
    rf"(?:and|to|-)\s*(?P<cur3>{_CURRENCY_TOKEN_PATTERN})?\s*(?P<high>{_NUM_PATTERN})\s*(?P<cur4>{_CURRENCY_TOKEN_PATTERN})?",
    re.IGNORECASE,
)

_FREE_RE = re.compile(r"(?:\bfree\b|\bno\s+cost\b|ฟรี|免费)", re.IGNORECASE)
_RATING_MIN_RE = re.compile(
    r"(?:rating\s*(?:>=?|at\s+least|above|over)|at\s+least|above|over|min(?:imum)?)\s*(\d(?:\.\d{1,2})?)\s*(?:stars?|★|/5|rating)?|"
    r"(\d(?:\.\d{1,2})?)\+\s*(?:stars?|★|rating)",
    re.IGNORECASE,
)
_DURATION_WEEKS_LTE_RE = re.compile(
    r"(?:under|less\s+than|at\s+most|within|<=?|ไม่เกิน)\s*(\d+(?:\.\d+)?)\s*(?:weeks?|wks?|สัปดาห์)",
    re.IGNORECASE,
)
_DURATION_HOURS_LTE_RE = re.compile(
    r"(?:under|less\s+than|at\s+most|within|<=?|ไม่เกิน)\s*(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|ชั่วโมง)",
    re.IGNORECASE,
)
_TOP_K_RE = re.compile(
    r"(?:top|best|recommend|show|give\s+me|find|list|แนะนำ)\s+(\d{1,2})\b",
    re.IGNORECASE,
)
_IN_STOCK_RE = re.compile(r"(?:\bin\s+stock\b|\bavailable\s+now\b|\bonly\s+available\b|มีสินค้า|พร้อมส่ง)", re.IGNORECASE)
_LOCATION_RE = re.compile(r"\b(?:in|near|around|at)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2})\b")

_MULTILINGUAL_ENTITY_HINTS: dict[str, tuple[str, ...]] = {
    "course": ("course", "courses", "class", "classes", "training", "program", "bootcamp", "workshop", "คอร์ส", "หลักสูตร", "课程"),
    "product": ("product", "products", "gear", "equipment", "item", "device", "gadget", "สินค้า", "ผลิตภัณฑ์", "产品", "商品"),
    "hotel": ("hotel", "hotels", "resort", "resorts", "stay", "accommodation", "room", "villa", "โรงแรม", "ที่พัก", "รีสอร์ท", "酒店"),
    "restaurant": ("restaurant", "restaurants", "cafe", "dining", "bistro", "eatery", "food", "ร้านอาหาร", "คาเฟ่", "餐厅"),
    "service": ("service", "services", "audit", "consulting", "coaching", "package", "บริการ", "服务"),
    "membership": ("membership", "memberships", "subscription", "plan", "pass", "สมาชิก", "会员"),
    "article": ("article", "articles", "guide", "guides", "blog", "tutorial", "บทความ", "文章"),
    "event": ("event", "events", "webinar", "conference", "meetup", "อีเวนต์", "活动"),
}

_DIFFICULTY_HINTS: dict[str, tuple[str, ...]] = {
    "beginner": ("beginner", "beginners", "intro", "introduction", "starter", "newbie", "basic", "fundamentals", "เริ่มต้น", "มือใหม่", "พื้นฐาน", "初学者", "入门"),
    "intermediate": ("intermediate", "mid-level", "ระดับกลาง", "中级"),
    "advanced": ("advanced", "expert", "pro", "mastery", "ระดับสูง", "高级"),
}

_CLEAN_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:can\s+you\s+)?(?:recommend|suggest|find|show|give)\s+(?:me\s+)?(?:a|an|some|the)?\s*",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Lightweight Unicode-script language detector."""
    if re.search(r"[\u0E00-\u0E7F]", text):
        return "th"
    if re.search(r"[\u1000-\u109F]", text):
        return "my"
    if re.search(r"[\u4E00-\u9FFF]", text):
        return "zh"
    if re.search(r"[\u3040-\u30FF]", text):
        return "ja"
    if re.search(r"[\uAC00-\uD7AF]", text):
        return "ko"
    if re.search(r"[\u0400-\u04FF]", text):
        return "ru"
    if re.search(r"[\u0600-\u06FF]", text):
        return "ar"
    return "en"


def _resolve_currency(token1: str | None, token2: str | None) -> str | None:
    for tok in (token1, token2):
        if tok:
            mapped = _CURRENCY_MAP.get(tok.strip().lower())
            if mapped:
                return mapped
    return None


def _to_float(num_str: str) -> float:
    return float(num_str.replace(",", "").strip())


class QueryParser:
    """Parses multilingual natural-language user preferences into StructuredQuery."""

    def __init__(
        self,
        registry: SchemaRegistry,
        llm_config: LLMConfig | None = None,
        default_top_k: int = 5,
    ) -> None:
        self.registry = registry
        self.llm_config = llm_config or LLMConfig()
        self.default_top_k = default_top_k

    def parse_deterministic(
        self,
        raw_query: str,
        *,
        website_id: str | None = None,
        top_k: int | None = None,
    ) -> StructuredQuery:
        """Fast, zero-LLM deterministic multilingual query parser."""
        text = " ".join((raw_query or "").split()).strip()
        language = detect_language(text)
        low = text.lower()

        hard_filters: list[MetadataFilter] = []
        soft_preferences: dict[str, Any] = {}
        warnings: list[str] = []

        # 1. Detect target entity type (multilingual hints + dynamic SchemaRegistry types)
        entity_type: str | None = None
        for etype, keywords in _MULTILINGUAL_ENTITY_HINTS.items():
            for kw in keywords:
                if (kw.isascii() and re.search(rf"\b{re.escape(kw)}\b", low)) or (not kw.isascii() and kw in text):
                    entity_type = etype
                    break
            if entity_type:
                break

        if entity_type is None:
            for custom_type in self.registry.list_entity_types():
                if re.search(rf"\b{re.escape(custom_type)}s?\b", low):
                    entity_type = custom_type
                    break

        # 2. Extract strict price constraints
        semantic_text = text
        range_match = _PRICE_RANGE_RE.search(text)
        if range_match:
            low_val = _to_float(range_match.group("low"))
            high_val = _to_float(range_match.group("high"))
            cur = _resolve_currency(range_match.group("cur1"), range_match.group("cur2")) or _resolve_currency(
                range_match.group("cur3"), range_match.group("cur4")
            )
            hard_filters.append(
                MetadataFilter(field="price", operator=FilterOperator.GTE, value=min(low_val, high_val), currency=cur)
            )
            hard_filters.append(
                MetadataFilter(field="price", operator=FilterOperator.LTE, value=max(low_val, high_val), currency=cur)
            )
            semantic_text = semantic_text.replace(range_match.group(0), " ")
        else:
            for pat in _PRICE_LTE_PATTERNS:
                m = pat.search(text)
                if m:
                    cur = _resolve_currency(m.group("cur1"), m.group("cur2"))
                    # Require currency or explicit price context to avoid confusing "under 8 weeks"
                    span_after = text[m.end() : m.end() + 15].lower()
                    if cur or not re.match(r"^\s*(?:weeks?|days?|hours?|mins?|minutes?|stars?|lessons?)", span_after):
                        val = _to_float(m.group("num"))
                        if cur or any(w in low for w in ("price", "cost", "budget", "cheap", "under", "below", "บาท", "ราคา")):
                            hard_filters.append(
                                MetadataFilter(field="price", operator=FilterOperator.LTE, value=val, currency=cur)
                            )
                            semantic_text = semantic_text.replace(m.group(0), " ")
                            break

            gte_m = _PRICE_GTE_RE.search(text)
            if gte_m:
                cur = _resolve_currency(gte_m.group("cur1"), gte_m.group("cur2"))
                if cur:
                    hard_filters.append(
                        MetadataFilter(
                            field="price",
                            operator=FilterOperator.GTE,
                            value=_to_float(gte_m.group("num")),
                            currency=cur,
                        )
                    )
                    semantic_text = semantic_text.replace(gte_m.group(0), " ")

        if _FREE_RE.search(text) and not any(f.field == "price" for f in hard_filters):
            hard_filters.append(MetadataFilter(field="price", operator=FilterOperator.LTE, value=0.0))

        # 3. Rating constraints
        rating_m = _RATING_MIN_RE.search(text)
        if rating_m:
            raw_r = rating_m.group(1) or rating_m.group(2)
            if raw_r:
                r_val = float(raw_r)
                if 0.0 < r_val <= 5.0:
                    hard_filters.append(MetadataFilter(field="rating", operator=FilterOperator.GTE, value=r_val))

        # 4. Duration constraints
        wk_m = _DURATION_WEEKS_LTE_RE.search(text)
        if wk_m:
            hard_filters.append(
                MetadataFilter(
                    field="duration_weeks",
                    operator=FilterOperator.LTE,
                    value=float(wk_m.group(1)),
                    unit="weeks",
                )
            )
        hr_m = _DURATION_HOURS_LTE_RE.search(text)
        if hr_m:
            hard_filters.append(
                MetadataFilter(
                    field="duration_minutes",
                    operator=FilterOperator.LTE,
                    value=round(float(hr_m.group(1)) * 60.0, 2),
                    unit="minutes",
                )
            )

        # 5. Availability constraint
        if _IN_STOCK_RE.search(text):
            hard_filters.append(MetadataFilter(field="availability", operator=FilterOperator.EQ, value=True))

        # 6. Location hint (strict when explicit capitalized proper place name follows "in/near")
        loc_m = _LOCATION_RE.search(text)
        if loc_m:
            candidate_loc = loc_m.group(1).strip()
            if candidate_loc.lower() not in ("english", "thai", "chinese", "python", "stock", "general", "total"):
                hard_filters.append(
                    MetadataFilter(field="location", operator=FilterOperator.CONTAINS, value=candidate_loc)
                )

        # 7. Soft preferences (difficulty)
        for diff_val, kws in _DIFFICULTY_HINTS.items():
            if any((kw.isascii() and re.search(rf"\b{re.escape(kw)}\b", low)) or (not kw.isascii() and kw in text) for kw in kws):
                soft_preferences["difficulty"] = diff_val
                break

        # 8. Sorting preferences
        sort_by: SortPreference | None = None
        if any(w in low for w in ("cheapest", "lowest price", "most affordable", "ถูกที่สุด", "最便宜")):
            sort_by = SortPreference(field="price", direction="asc")
        elif any(w in low for w in ("highest rated", "top rated", "best rated", "คะแนนสูงสุด", "评分最高")):
            sort_by = SortPreference(field="rating", direction="desc")
        elif any(w in low for w in ("most popular", "trending", "bestselling", "ยอดนิยม", "最热门")):
            sort_by = SortPreference(field="total_enrollments", direction="desc")
        elif any(w in low for w in ("newest", "latest", "most recent", "ใหม่ล่าสุด", "最新")):
            sort_by = SortPreference(field="last_updated", direction="desc")

        # 9. Requested top_k
        resolved_top_k = top_k or self.default_top_k
        if top_k is None:
            tk_m = _TOP_K_RE.search(text)
            if tk_m:
                resolved_top_k = max(1, min(25, int(tk_m.group(1))))

        # 10. Clean semantic query
        semantic_clean = _CLEAN_PREFIX_RE.sub("", semantic_text).strip(" .?!,")
        semantic_clean = " ".join(semantic_clean.split()) or text

        return StructuredQuery(
            raw_query=text,
            intent=IntentType.RECOMMENDATION,
            language=language,
            website_id=website_id,
            entity_type=entity_type,
            semantic_query=semantic_clean,
            hard_filters=hard_filters,
            soft_preferences=soft_preferences,
            sort_by=sort_by,
            top_k=resolved_top_k,
            warnings=warnings,
        )

    async def parse(
        self,
        raw_query: str,
        *,
        website_id: str | None = None,
        top_k: int | None = None,
    ) -> StructuredQuery:
        """Parse query deterministically, optionally enriching via structured LLM output."""
        det = self.parse_deterministic(raw_query, website_id=website_id, top_k=top_k)
        if not self.llm_config.enable_query_parser_llm or not self.llm_config.api_key:
            return det

        schema_types = self.registry.list_entity_types()
        prompt = (
            "Parse the user recommendation request into JSON matching:\n"
            '{"entity_type": str|null, "semantic_query": str, '
            '"hard_filters": [{"field": str, "operator": "eq|neq|lt|lte|gt|gte|in|contains", "value": any, "currency": str|null}], '
            '"soft_preferences": {str: any}, "sort_by": {"field": str, "direction": "asc|desc"}|null, "top_k": int}\n'
            f"Known entity types: {schema_types}\n"
            "Rules:\n"
            "- Only put explicit strict requirements (budgets, minimum ratings, availability, locations) in hard_filters.\n"
            "- Put flexible preferences (difficulty, tone, style) in soft_preferences.\n"
            "- NEVER invent constraints not present in the query.\n"
            f"User query: {raw_query}"
        )
        try:
            import litellm

            resp = await litellm.acompletion(
                model=self.llm_config.provider,
                api_key=self.llm_config.api_key,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": "You output strict JSON query structures. Never output SQL."},
                    {"role": "user", "content": prompt},
                ],
            )
            payload: dict[str, Any] = json.loads(resp.choices[0].message.content or "{}")
            merged_filters = [
                MetadataFilter.model_validate(f)
                for f in (payload.get("hard_filters") or [])
                if isinstance(f, dict)
            ]
            # Preserve deterministic hard filters if LLM missed explicit numeric bounds
            existing_fields = {f.field for f in merged_filters}
            for df in det.hard_filters:
                if df.field not in existing_fields:
                    merged_filters.append(df)

            return StructuredQuery(
                raw_query=det.raw_query,
                intent=IntentType.RECOMMENDATION,
                language=det.language,
                website_id=website_id,
                entity_type=payload.get("entity_type") or det.entity_type,
                semantic_query=payload.get("semantic_query") or det.semantic_query,
                hard_filters=merged_filters,
                soft_preferences={**det.soft_preferences, **(payload.get("soft_preferences") or {})},
                sort_by=SortPreference.model_validate(payload["sort_by"]) if isinstance(payload.get("sort_by"), dict) else det.sort_by,
                top_k=top_k or int(payload.get("top_k") or det.top_k),
                warnings=det.warnings,
            )
        except Exception as exc:
            logger.warning("LLM query parser failed; falling back to deterministic parser: %s", exc)
            det.warnings.append(f"LLM query parser unavailable; used deterministic parser ({exc}).")
            return det
