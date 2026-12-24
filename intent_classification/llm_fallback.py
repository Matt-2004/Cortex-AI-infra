"""Stage 5 — Groq LLM fallback (thinking disabled) and multilingual prompt guidance."""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from typing import Any

from .context import DEFAULT_LABELS, detect_query_language

logger = logging.getLogger("cortex.intent.llm_fallback")


class LLMFallbackError(RuntimeError):
    """Raised when the Groq LLM fallback call fails."""


_PROMPT_GUIDANCE_BY_LANG: dict[str, str] = {
    "en": (
        "Could not determine a clear intent from your message. "
        "Please write a clear prompt stating whether you are asking a store policy question, "
        "looking for a recommendation, or requesting an action. Suitable prompts you can use:\n"
        '- Suitable policy prompt: "What is your return and refund policy if I already opened the box?"\n'
        '- Suitable recommendation prompt: "Can you recommend noise-canceling headphones under $150 for commuting?"\n'
        '- Suitable agent prompt: "Please cancel order #12345 right away."'
    ),
    "th": (
        "ยังไม่สามารถระบุความต้องการที่ชัดเจนจากข้อความของคุณได้ "
        "กรุณาพิมพ์คำสั่งให้ชัดเจน (Clear Prompt) ว่าต้องการสอบถามเงื่อนไขนโยบาย ขอคำแนะนำสินค้า หรือให้ดำเนินการแทน "
        "ตัวอย่างคำสั่งที่เหมาะสม (Suitable Prompt):\n"
        '- สอบถามนโยบาย: "ถ้าแกะกล่องสินค้าแล้ว สามารถส่งคืนหรือขอคืนเงินได้ภายในกี่วันครับ"\n'
        '- ขอคำแนะนำ: "ช่วยแนะนำหูฟังตัดเสียงรบกวน งบไม่เกิน 3,000 บาทให้หน่อยค่ะ"\n'
        '- สั่งให้ดำเนินการ: "ช่วยกดยกเลิกคำสั่งซื้อเลขที่ 12345 ให้ตอนนี้เลยครับ"'
    ),
    "zh": (
        "暂时无法从您的输入中识别出明确的意图。请提供清晰明确的提示词（Clear Prompt），"
        "说明您是想咨询规则政策、获取推荐建议，还是需要代为执行操作。合适的提示词示例（Suitable Prompt）：\n"
        "- 政策咨询示例：“商品拆封后七天内还能申请退货退款吗？”\n"
        "- 推荐建议示例：“预算1500元以内，求推荐一款适合通勤的降噪耳机。”\n"
        "- 代办操作示例：“请帮我立即取消订单号 123456。”"
    ),
    "my": (
        "သင့်မေးခွန်းမှ တိကျသော ရည်ရွယ်ချက်ကို မခွဲခြားနိုင်သေးပါ။ "
        "မူဝါဒမေးမြန်းလိုခြင်း၊ အကြံပြုချက်တောင်းခံလိုခြင်း သို့မဟုတ် လုပ်ဆောင်ချက်တစ်ခုခု စေခိုင်းလိုခြင်းကို "
        "ရှင်းလင်းသော မေးခွန်း (Clear Prompt) ဖြင့် ရေးသားပေးပါ။ သင့်တော်သော နမူနာမေးခွန်းများ (Suitable Prompt) -\n"
        '- မူဝါဒမေးမြန်းရန် - "ဘူးဖောက်ပြီးသား ပစ္စည်းကို ဘယ်နှစ်ရက်အတွင်း ပြန်လဲလို့ ရနိုင်ပါသလား"\n'
        '- အကြံပြုချက်တောင်းရန် - "ကျောင်းသားသုံးဖို့ ဈေးသက်သာပြီး ဘက်ထရီခံတဲ့ လက်တော့ပ်လေး ညွှန်းပေးပါဦး"\n'
        '- လုပ်ဆောင်ချက်စေခိုင်းရန် - "အော်ဒါနံပါတ် 12345 ကို အခုပဲ ပယ်ဖျက်ပေးပါဦး"'
    ),
}


def build_prompt_guidance(lang: str, custom_message: str | None = None) -> str:
    """Return clear-prompt & suitable-prompt guidance matched to the user's query language."""
    fallback = _PROMPT_GUIDANCE_BY_LANG.get(lang, _PROMPT_GUIDANCE_BY_LANG["en"])
    if custom_message and len(custom_message.strip()) >= 35:
        cleaned = custom_message.strip()
        if lang in ("th", "zh", "my") and detect_query_language(cleaned) != lang:
            return fallback
        return cleaned
    return fallback


_LLM_SYSTEM_PROMPT = (
    "/no_think\n"
    "You are a fast, deterministic multilingual intent adjudicator. "
    "Do NOT use chain-of-thought or <think> tags. Respond immediately with a single JSON object.\n\n"
    "Valid intents (exact strings):\n"
    '1. "policy questions": Questions (direct or indirect/situational) about store/service rules, return/refund/exchange '
    "policies, warranty coverage, shipping fees/timelines, payment rules, membership terms, or data privacy — including "
    'when the user expresses uncertainty about rules (e.g. "idk how returns work", "bought wrong size, am I stuck with it?").\n'
    '2. "recommendation system": Requests asking for product, gift, movie, book, podcast, course, app, restaurant, '
    "or travel suggestions, comparisons, OR indirect indecision / choice delegation where the user cannot decide and asks "
    'you to pick/choose/decide for them (e.g. "I don\'t know what to choose, choose something for me", "surprise me", '
    '"you pick", "เลือกไม่ถูก เลือกให้หน่อย", "不知道买啥你帮我挑一个").\n'
    '3. "agent": Direct or indirect commands asking the assistant to perform an action on the user\'s account, order, cart, '
    "schedule, email, bill, or support ticket (e.g. cancel/modify an order or subscription, pick a shipping option on an open "
    "order and confirm, track a parcel, push a meeting back because they are running late, forward/summarize emails, add/remove "
    "cart items, pay a bill, set a reminder).\n\n"
    "Decision rules:\n"
    '- Set "can_solve": true whenever the user\'s query (direct OR indirect, given prior conversation turns if any) maps to '
    'one of the 3 valid intents above (including open-ended choice delegation -> "recommendation system").\n'
    '- Set "can_solve": false ONLY if the query is gibberish, a bare greeting, completely unrelated/out-of-domain, or a bare '
    'isolated noun/number (e.g. just "order 123" or "refund") where policy vs. agent vs. recommendation cannot be distinguished.\n'
    '- When "can_solve" is false, set "intent": null and write "guidance_message" IN THE EXACT SAME LANGUAGE as the '
    "user's latest query (English, Thai, Chinese, Burmese, etc.). The guidance_message MUST: "
    "(a) ask the user for a clear prompt stating their goal, and "
    "(b) give 2-3 suitable prompt examples relevant to their words.\n\n"
    "Output JSON schema:\n"
    '{"can_solve": boolean, "intent": string | null, "confidence": number, "guidance_message": string | null}'
)


class GroqLLMFallback:
    """Groq JSON-mode adjudicator for low-confidence or conflicting intent predictions."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "openai/gpt-oss-20b",
        labels: list[str] | None = None,
        timeout_s: float = 20.0,
        enabled: bool = True,
    ) -> None:
        self.api_key = api_key or ""
        self.model = model
        self.labels = list(labels or DEFAULT_LABELS)
        self.timeout_s = timeout_s
        self.enabled = enabled

    @property
    def is_configured(self) -> bool:
        return bool(self.enabled and self.api_key)

    def _call_groq(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        if not self.api_key:
            raise LLMFallbackError("GROQ_API_KEY is not configured for LLM fallback.")

        base_payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 360,
            "response_format": {"type": "json_object"},
        }

        payload_variants = [base_payload]
        model_low = self.model.lower()
        if "gpt-oss" in model_low:
            payload_variants = [dict(base_payload, reasoning_effort="low", max_tokens=1024), base_payload]
        elif "qwen3" in model_low:
            payload_variants = [dict(base_payload, reasoning_effort="none"), base_payload]

        last_err: Exception | None = None
        for payload_dict in payload_variants:
            try:
                req = urllib.request.Request(
                    "https://api.groq.com/openai/v1/chat/completions",
                    data=json.dumps(payload_dict).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                        "User-Agent": "CortexIntentClassifier/1.0",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"] or ""
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
                return json.loads(content)
            except urllib.error.HTTPError as err:
                body = err.read().decode("utf-8", errors="replace")[:300]
                last_err = LLMFallbackError(f"Groq HTTP {err.code}: {body}")
                if err.code == 400 and len(payload_variants) > 1:
                    continue
                raise last_err from err
            except Exception as exc:
                last_err = LLMFallbackError(f"Groq fallback request failed: {type(exc).__name__}: {exc}")
                raise last_err from exc
        assert last_err is not None
        raise last_err

    def resolve(self, ctx: dict[str, Any], fusion_res: dict[str, Any]) -> dict[str, Any]:
        """Resolve <= threshold uncertainty via Groq without thinking."""
        if not self.enabled:
            return {
                "can_solve": False,
                "intent": None,
                "confidence": float(fusion_res["confidence"]),
                "guidance_message": build_prompt_guidance(ctx["language"]),
                "error": "disabled",
            }

        history_lines = [
            f"- User: {t['query']} -> Intent: {t.get('intent')}"
            for t in ctx["history"][-3:]
        ]
        fusion_summary = {
            lbl: round(float(p), 3)
            for lbl, p in zip(self.labels, fusion_res["fused_probs"])
        }
        user_payload = (
            f"Recent conversation context:\n{chr(10).join(history_lines) if history_lines else '(none)'}\n\n"
            f"Latest user query (language={ctx['language']}): {ctx['raw_query']}\n"
            f"Context-resolved query: {ctx['resolved_query']}\n"
            f"Candidate fusion scores: {json.dumps(fusion_summary, ensure_ascii=False)}"
        )

        try:
            parsed = self._call_groq(
                [
                    {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ]
            )
        except Exception as exc:
            logger.warning("Intent LLM fallback failed: %s", exc)
            return {
                "can_solve": False,
                "intent": None,
                "confidence": float(fusion_res["confidence"]),
                "guidance_message": build_prompt_guidance(ctx["language"]),
                "error": type(exc).__name__,
            }

        can_solve = bool(parsed.get("can_solve"))
        intent = parsed.get("intent")
        try:
            llm_conf = float(parsed.get("confidence", 0.90 if can_solve else 0.0))
        except (TypeError, ValueError):
            llm_conf = 0.90 if can_solve else 0.0
        llm_conf = min(max(llm_conf, 0.0), 1.0)

        if can_solve and intent in self.labels:
            return {
                "can_solve": True,
                "intent": intent,
                "confidence": max(llm_conf, 0.86),
                "guidance_message": None,
            }

        return {
            "can_solve": False,
            "intent": None,
            "confidence": llm_conf,
            "guidance_message": build_prompt_guidance(ctx["language"], parsed.get("guidance_message")),
        }
