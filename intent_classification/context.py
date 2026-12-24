"""Stage 1 — Context resolution and multilingual script detection."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

DEFAULT_LABELS: list[str] = ["policy questions", "recommendation system", "agent"]
LANGUAGES: list[str] = ["en", "th", "zh", "my"]
LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "th": "Thai",
    "zh": "Chinese",
    "my": "Burmese",
}

CANONICAL_INTENT_MAP: dict[str, str] = {
    "policy questions": "policy",
    "recommendation system": "recommendation",
    "agent": "agentic",
}


def to_canonical_intent(raw_intent: str | None) -> str | None:
    """Map trained model label to canonical pipeline routing key."""
    if raw_intent is None:
        return None
    return CANONICAL_INTENT_MAP.get(raw_intent, raw_intent)


class ConversationContext:
    """Lightweight rolling conversation state for multi-turn intent resolution."""

    def __init__(self, max_turns: int = 6, labels: list[str] | None = None) -> None:
        self.max_turns = max_turns
        self._labels = list(labels or DEFAULT_LABELS)
        self._turns: list[dict[str, Any]] = []

    @property
    def turns(self) -> list[dict[str, Any]]:
        return list(self._turns)

    def add_turn(self, query: str, intent: str | None) -> None:
        cleaned = " ".join(unicodedata.normalize("NFC", str(query or "")).split())
        if cleaned and intent in self._labels:
            self._turns.append({"query": cleaned, "intent": intent})
            if len(self._turns) > self.max_turns:
                self._turns = self._turns[-self.max_turns :]

    def clear(self) -> None:
        self._turns.clear()


def detect_query_language(text: str | None) -> str:
    """Detect script/language of the latest query so responses always match user language."""
    counts = {"my": 0, "th": 0, "zh": 0, "en": 0}
    for ch in text or "":
        cp = ord(ch)
        if (0x1000 <= cp <= 0x109F) or (0xAA60 <= cp <= 0xAA7F):
            counts["my"] += 1
        elif 0x0E00 <= cp <= 0x0E7F:
            counts["th"] += 1
        elif (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
            counts["zh"] += 1
        elif (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A):
            counts["en"] += 1

    non_latin_best = max(("my", "th", "zh"), key=lambda k: counts[k])
    if counts[non_latin_best] > 0:
        return non_latin_best
    return "en"


_CONTINUATION_RE = re.compile(
    r"^(what about|how about|and if|and for|what if|any cheaper|or under|under \$?\d+|below \$?\d+|"
    r"how much if|and in |what else|anything else|another one|"
    r"แล้วถ้า|ถ้างบ|แล้วรุ่น|แล้วแบบ|อันที่ถูกกว่า|สีอื่น|รุ่นอื่น|"
    r"那如果|那要是|那预算|那两千|那一千|还有别的|还有其他|换个|便宜点的|"
    r"ဒါဆို|အဲဒါဆို|ဈေးပိုသက်သာ|တခြားဟာ)",
    re.IGNORECASE,
)

_ANAPHORA_RE = re.compile(
    r"(\b(it|that one|this one|this item|that item|the first one|the second one|those|them)\b|"
    r"(อันนี้|อันนั้น|ตัวนี้|ตัวนั้น|รุ่นนี้|รุ่นนั้น|รายการนี้|ออเดอร์นี้)|"
    r"(这个|那个|这款|那款|这件|那件|这单|那单)|"
    r"(ဒီဟာ|အဲဒါ|အဲဒီဟာ|ဒီပစ္စည်း|ဒီအော်ဒါ))",
    re.IGNORECASE,
)

_STANDALONE_INTENT_CUE_RE = re.compile(
    r"(\b(policy|refund|return|warranty|recommend|suggest|cancel|track|book|reschedule|forward|reorder|ticket)\b|"
    r"(นโยบาย|คืนเงิน|คืนสินค้า|ประกัน|แนะนำ|ยกเลิก|เช็กพัสดุ|เลื่อนนัด|ใส่ตะกร้า)|"
    r"(政策|规定|退货|退款|保修|推荐|安利|种草|取消|查一下|改到|报修|工单)|"
    r"(မူဝါဒ|ငွေပြန်အမ်း|အာမခံ|ညွှန်းပေး|အကြံပေး|ပယ်ဖျက်|ရွှေ့ပေး|ပေးချေ))",
    re.IGNORECASE,
)


def extract_history(context: Any) -> list[dict[str, Any]]:
    """Normalize conversation history from ConversationContext, list, or API context dict."""
    if context is None:
        return []
    if isinstance(context, ConversationContext):
        return context.turns
    if isinstance(context, dict):
        # Accept structured dict shapes from FastAPI clients:
        #   {"turns": [...]}, {"history": [...]}, or {"previous_query": "...", "previous_intent": "..."}
        raw_turns = context.get("turns") or context.get("history")
        if isinstance(raw_turns, (list, tuple)):
            return extract_history(raw_turns)
        prev_q = context.get("previous_query") or context.get("last_query")
        if isinstance(prev_q, str) and prev_q.strip():
            return [{"query": prev_q.strip(), "intent": context.get("previous_intent") or context.get("last_intent")}]
        return []
    if isinstance(context, (list, tuple)):
        turns: list[dict[str, Any]] = []
        for item in context:
            if isinstance(item, dict):
                q = item.get("query") or (item.get("content") if item.get("role") == "user" else None)
                if q and str(q).strip():
                    turns.append({"query": str(q).strip(), "intent": item.get("intent")})
            elif isinstance(item, str) and item.strip():
                turns.append({"query": item.strip(), "intent": None})
        return turns
    return []


def resolve_context(query: str, context: Any = None) -> dict[str, Any]:
    """Stage 1: Normalize query, detect language, and resolve multi-turn references."""
    raw_query = " ".join(unicodedata.normalize("NFC", str(query or "")).split())
    lang = detect_query_language(raw_query)
    history = extract_history(context)

    resolved_query = raw_query
    semantic_query = raw_query
    prior_intent = None
    context_used = False
    is_continuation = False

    if raw_query and history:
        last_turn = history[-1]
        last_q = last_turn["query"]
        has_own_cue = bool(_STANDALONE_INTENT_CUE_RE.search(raw_query))

        if _CONTINUATION_RE.search(raw_query) or (len(raw_query) <= 22 and not has_own_cue):
            resolved_query = f"{last_q} — {raw_query}"
            semantic_query = resolved_query
            prior_intent = last_turn.get("intent")
            context_used = True
            is_continuation = True
        elif _ANAPHORA_RE.search(raw_query):
            # Keep raw_query clean for rule detection so intent shifts (e.g. recommend -> add to cart) work cleanly
            semantic_query = f"{raw_query} (context: {last_q})"
            context_used = True

    return {
        "raw_query": raw_query,
        "resolved_query": resolved_query,
        "semantic_query": semantic_query,
        "language": lang,
        "prior_intent": prior_intent,
        "context_used": context_used,
        "is_continuation": is_continuation,
        "history": history,
    }
