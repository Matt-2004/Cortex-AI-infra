"""Stage 2 — Deterministic multilingual rule-based detection with conflict & noise guards."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np

from .context import DEFAULT_LABELS

_BARE_GREETING_RE = re.compile(
    r"^(hi|hello|hey|hi there|good morning|good afternoon|good evening|thanks|thank you|ok|okay|yo|"
    r"สวัสดี|สวัสดีครับ|สวัสดีค่ะ|หวัดดี|ขอบคุณ|ขอบคุณครับ|ขอบคุณค่ะ|"
    r"你好|您好|嗨|哈喽|早上好|晚上好|谢谢|"
    r"မင်္ဂလာပါ|ကျေးဇူးတင်ပါတယ်)[!.?~，。！？\s]*$",
    re.IGNORECASE,
)

# Conditional / interrogative guards that indicate a policy inquiry rather than an imperative agent command
_POLICY_QUESTION_GUARD_RE = re.compile(
    r"(\b(if i|am i|can i|could i|may i|do i|will i|do you|does the|does your|is there|are there|"
    r"how many (calendar )?days|how long|who covers|what happens|what('s| is) your|policy|penalized|penalty|allowed to)\b|"
    r"(ถ้า|กรณี|หาก|ไหม|มั้ย|หรือเปล่า|รึเปล่า|กี่วัน|กี่บาท|เท่าไหร่|ยังไง|อย่างไร|เงื่อนไข|นโยบาย)|"
    r"(如果|要是|假如|能不能|还能.*吗|会不会|怎么算|怎么折算|怎么规定|多久|几个工作日|多少天|政策|规定|规则|吗[？?]?$)|"
    r"(ရင်|ဆိုရင်|လို့ရလား|လို့ရသလဲ|ရနိုင်မလား|ရနိုင်ပါသလား|ပါသလား|သလား|တာလား|မှာလား|ဘယ်နှစ်ရက်|ဘယ်လောက်|မူဝါဒ|စည်းကမ်း|ဒဏ်ကြေး))",
    re.IGNORECASE,
)

_HARD_RULES = {
    "policy questions": re.compile(
        r"(\b(what('s| is) your .* policy|return policy|refund policy|privacy policy|shipping policy|"
        r"warranty policy|cancellation policy|does .* warranty cover|covered under warranty)\b|"
        r"(สอบถามเรื่องการ(คืนสินค้า|เคลมประกัน|ขอคืนเงิน|เปลี่ยนไซส์)|เงื่อนไขการ(คืน|เคลม|เปลี่ยน|ยกเลิก)|"
        r"นโยบายการ(คืน|เคลม|จัดส่ง|เป็นส่วนตัว))|"
        r"(关于.*是怎么规定的|保修期是多久|算在(免费)?质保范围内吗|退换货政策|退款金额怎么折算)|"
        r"(မူဝါဒလေး\s*သိချင်|အာမခံသက်တမ်း\s*ဘယ်လောက်|အာမခံအကျုံးဝင်လား|စည်းကမ်းချက်))",
        re.IGNORECASE,
    ),
    "recommendation system": re.compile(
        r"(\b(can you recommend|what would you recommend|you'd recommend|you'd suggest|would you suggest|"
        r"any .* gift ideas|help me pick out|choose me something|should i choose the .* or )\b|"
        r"(ช่วยแนะนำ|มี.*แนะนำ(บ้าง|ไหม|มั้ย)|รุ่นไหน(ดีครับ|ดีคะ|ดีค่ะ|คุ้มสุด|น่าใช้)|ป้ายยาหน่อย)|"
        r"(求推荐|给我推荐|推荐几(个|部|款|本)|有没有.*推荐|求安利|求种草)|"
        r"(ညွှန်းပေးပါဦး|ညွှန်းပေးပါ|အကြံပေးပါဦး|အကြံပေးပါလား|အကြံပေးပါ|ဘယ်မော်ဒယ်ကောင်းမလဲ))",
        re.IGNORECASE,
    ),
    "agent": re.compile(
        r"(\b((please |go ahead and )?(cancel|track) (order|parcel) #?\d+|"
        r"terminate my .* subscription|reschedule my (meeting|appointment)|"
        r"push my .* appointment back|forward the .* to |"
        r"(file|open) a support ticket|add .* to (my |the )?(shopping )?cart|"
        r"submit a (refund|return) request|start a return request|"
        r"pay my .* bill now|reset my account password|set a reminder to)\b|"
        r"((ช่วย)?(กด)?ยกเลิก(คำสั่งซื้อ|ออเดอร์)(เลขที่|หมายเลข)\s*\d+|"
        r"เช็กสถานะพัสดุเลขที่\s*\d+|เลื่อน(นัด|คิว).*(ไปเป็น|ให้ที|ให้หน่อย)|"
        r"หยิบ.*ใส่ตะกร้า|ชำระบิล.*ให้เลย|รีเซ็ตรหัสผ่านบัญชี|ตั้ง(เวลา)?(เตือน|แจ้งเตือน)ให้)|"
        r"((马上|直接)?帮我把.*(\d+\s*号)?订单(撤回)?取消|帮我查一下单号\s*\d+|"
        r"麻烦(帮我)?把.*(会|会议)改(到|约到)|帮我(报修一下|提交一个售后工单)|"
        r"帮我重置一下登录密码)|"
        r"(အော်ဒါ(နံပါတ်)?\s*\d+\s*ကို.*ပယ်ဖျက်ပေးပါ|ပါဆယ်နံပါတ်\s*\d+.*စစ်ကြည့်ပေးပါ|"
        r"ရက်ချိန်းကို.*ရွှေ့ပေးပါ|ဘေလ်ကို.*ပေးချေပေးပါ|အီးမေးလ်\s*(ဆက်)?ပို့ပေးပါ|"
        r"သတိပေးချက်လေး\s*(မှတ်ထား|ပေးထား)ပေးပါ|ဈေးဝယ်ခြင်းထဲကို.*ထည့်ပေး))",
        re.IGNORECASE,
    ),
}

_CONDITIONAL_ACTION_RE = re.compile(
    r"(\b(if i|can i|could i|when i|after i)\s+(cancel|terminate|return|close|delete|unsubscribe)\b|"
    r"(ถ้า|กรณี|หาก)\s*(กด)?(ยกเลิก|คืน|ลบ)|"
    r"(如果|要是|假如).*(取消|退货|注销)|"
    r"(ဖျက်လိုက်ရင်|ရပ်လိုက်ရင်|ပယ်ဖျက်ချင်ရင်))",
    re.IGNORECASE,
)

# Indirect choice-paralysis / choice-delegation recommendation cues (EN, TH, ZH, MY)
_INDIRECT_REC_RE = re.compile(
    r"(\b((don't|do not) know|idk|dunno|no (idea|clue)|not sure|can't (decide|make up my mind)|cannot decide|hard to choose|torn|stuck)\b"
    r".*\b(what to (choose|pick|buy|get|watch|eat|read|wear|order)|choose (something|one)|pick (something|one)|you (choose|pick|decide)|help me (choose|pick|decide)|surprise me)\b|"
    r"\b(choose something( .*)? for me|pick something( .*)? for me|just (pick|choose) (one|something)( for me)?|"
    r"you (pick|choose|decide) for me|surprise me|which (one )?would you (pick|choose|go with)|help me decide what to)\b|"
    r"(เลือกไม่ถูก|ตัดสินใจไม่ได้|คิดไม่ออก.*(ซื้อ|กิน|ดู|อ่าน|เลือก)|ไม่รู้จะ(เลือก|ซื้อ|กิน|ดู).*ดี|"
    r"เลือกให้(หน่อย|ที|เลย|สักอัน)|อะไรก็ได้.*(เลือก|เอามา|จัดมา)|แล้วแต่(คุณ|เธอ)เลย|ถ้าเป็น(คุณ|เธอ)จะ(เอา|เลือก)(ตัว|อัน)ไหน)|"
    r"(不知道(买|选|吃|看|送)(什么|啥|哪个)|完全没主意|选择困难症|拿不定主意|纠结.*(买|选|看|哪个|哪部)|"
    r"你(帮|替)我(挑|选|定|决定)|随便(挑|选|来)(一?个|一款)|换你会选哪(个|款)|你看着办)|"
    r"(ဘာ(ဝယ်|ရွေး|စား|ကြည့်|ပေး)ရ(မလဲ|မှန်း)\s*(မသိ|စဉ်းစားမရ)|ဆုံးဖြတ်လို့မရ|ဝေခွဲမရ|"
    r"(ကောင်းတာ|အဆင်ပြေတာ).*ရွေးပေး|ဘာဖြစ်ဖြစ်.*ရွေးပေး|မင်း(သာ)?ဆိုရင်\s*ဘယ်(ဟာ|တစ်ခု)))",
    re.IGNORECASE,
)

# Excludes policy topics and account/order execution targets so hard negatives never trigger _INDIRECT_REC_RE
_INDIRECT_REC_EXCLUSION_RE = re.compile(
    r"(\b(return|refund|exchange|cancel|terminate|shipping|delivery|courier|warranty|policy|process|rules|fee|penalty|"
    r"allowed|account|points|receipt|order|parcel|cart|checkout|check out|confirm|book|reschedule|pay|bill|card|slot|appointment|meeting|email|ticket)\b|"
    r"(คืนของ|คืนเงิน|เปลี่ยนสินค้า|ยกเลิก|ส่งของ|ส่งด่วน|ขนส่ง|ประกัน|ขั้นตอน|นโยบาย|เงื่อนไข|ค่าธรรมเนียม|ใบเสร็จ|ออเดอร์|คำสั่งซื้อ|พัสดุ|ตะกร้า|ชำระ|จ่าย|บิล|นัด|ประชุม|อีเมล|เมล|ยืนยัน)|"
    r"(退货|退款|换货|取消|退掉|发货|加急|顺丰|快递|保修|售后|流程|手续费|违约金|规则|政策|规定|订单|这单|那单|单子|购物车|结账|付款|账单|水电费|会议|邮件|发票|工单)|"
    r"(ပြန်ပို့|ပြန်လဲ|ငွေပြန်အမ်း|ဖျက်|ပယ်ဖျက်|ပို့ဆောင်|အမြန်ပို့|အာမခံ|အဆင့်|မူဝါဒ|စည်းကမ်း|ဘောင်ချာ|အော်ဒါ|ပါဆယ်|ခြင်းထဲ|ဘေလ်|ရက်ချိန်း|အစည်းအဝေး|အီးမေးလ်|အတည်ပြု))",
    re.IGNORECASE,
)

_SOFT_CUES = {
    "policy questions": re.compile(
        r"(\b(policy|warranty|customs|penalized|penalty|expire|privacy|fine print|eligible for refund)\b|"
        r"(เงื่อนไข|นโยบาย|เคลมประกัน|ค่าธรรมเนียม|ส่งฟรี|วันทำการ|ส่วนต่างคืน)|"
        r"(政策|规定|质保|保修期|包邮|违约金|滞纳金|税费|原路退回)|"
        r"(မူဝါဒ|စည်းကမ်း|အာမခံ|ဒဏ်ကြေး|ပို့ဆောင်ခ\s*အခမဲ့))",
        re.IGNORECASE,
    ),
    "recommendation system": re.compile(
        r"(\b(recommend|suggest|gift idea|gift ideas|underrated|similar vibe|which .* should i)\b|"
        r"(แนะนำ|รุ่นไหน|ตัวไหนดี|น่าดู|อร่อย|คุ้มสุด|ของขวัญ)|"
        r"(推荐|安利|种草|性价比|哪款|哪本|值得去|值得一看|送什么)|"
        r"(ညွှန်းပေး|အကြံပေး|ကောင်းမလဲ|သင့်တော်တဲ့|ရွေးပေးပါ))",
        re.IGNORECASE,
    ),
    "agent": re.compile(
        r"(\b(reschedule|forward the|add .* to (my |the )?(shopping )?cart|reorder|support ticket|set a reminder|reset my .* password)\b|"
        r"(ช่วยกดยกเลิก|เลื่อนนัด|เลื่อนคิว|ส่งไฟล์|ตั้งเวลาเตือน|ตั้งแจ้งเตือน|ใส่ตะกร้า|ชำระบิล)|"
        r"(帮我把|马上帮我|撤回取消|改到|发到.*邮箱|帮我报修|售后工单|提醒我)|"
        r"(ပယ်ဖျက်ပေးပါ|ရွှေ့ပေးပါ|ပေးချေပေးပါ|ပို့ပေးပါ|မှတ်ထားပေးပါ|ထည့်ပေးထားပါ))",
        re.IGNORECASE,
    ),
}

# Explicit business/commerce/policy terms that must NEVER be treated as out-of-domain coding/general requests
_IN_DOMAIN_BUSINESS_GUARD_RE = re.compile(
    r"(\b(recommend|recommendation|suggest|course|courses|class|classes|bootcamp|book|books|tutorial|"
    r"monitor|laptop|keyboard|headphones|product|products|shop|store|buy|purchase|price|pricing|budget|"
    r"policy|refund|return|warranty|shipping|delivery|order|parcel|cart|checkout|subscription|membership|"
    r"promo code|discount code|coupon code|voucher code|qr code|dress code|pin code|zip code|postal code|access code)\b|"
    r"(แนะนำ|คอร์ส|หนังสือ|สินค้า|นโยบาย|คืนเงิน|ออเดอร์|รหัสส่วนลด)|"
    r"(推荐|课程|书|商品|政策|退款|订单|优惠码|折扣码)|"
    r"(ညွှန်း|အကြံပေး|သင်တန်း|စာအုပ်|မူဝါဒ|အော်ဒါ))",
    re.IGNORECASE,
)

# Clearly out-of-domain code-generation, debugging, math homework, or creative-writing requests
_OUT_OF_DOMAIN_REQUEST_RE = re.compile(
    r"(\b(give me|write( me)?|generate|create|show me|make( me)?|build( me)?|fix|debug|refactor|implement|code)\b"
    r".{0,40}\b(code|script|snippet|function|algorithm|program|regex|sql query|html|css|python|javascript|typescript|java|c\+\+|c#|golang|rust|php|ruby|swift|kotlin|bash)\b|"
    r"\b(python|javascript|typescript|java|c\+\+|c#|golang|rust|sql|html|css|bash|react|node\.?js)\s+"
    r"(code|script|snippet|function|program|example|error|bug|syntax|loop|class)\b|"
    r"\b(write (me )?a (poem|essay|story|song|haiku)|tell (me )?a joke|solve (this |the )?(math |algebra )?(equation|problem))\b|"
    r"(เขียนโค้ด|ขอโค้ด|แก้โค้ด|ช่วยเขียนโปรแกรม)|"
    r"(写(一段|个|一下)?.*代码|给我.*代码|帮我写.*(程序|脚本|函数)|代码怎么写|调试代码)|"
    r"(ကုဒ်.*ရေးပေး|ပရိုဂရမ်.*ရေးပေး))",
    re.IGNORECASE,
)


def is_out_of_domain_request(text: str) -> bool:
    """Detect clearly out-of-domain requests (e.g. code generation, poems, math) without blocking business queries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _IN_DOMAIN_BUSINESS_GUARD_RE.search(cleaned):
        return False
    return bool(_OUT_OF_DOMAIN_REQUEST_RE.search(cleaned))


def is_gibberish_or_non_text(text: str) -> bool:
    """Detect non-text symbols or keyboard-mash gibberish without false-positives across word boundaries."""
    if not text:
        return True
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if len(letters) < 2:
        return True
    if all(ord(ch) < 128 for ch in letters):
        alpha_str = "".join(letters).lower()
        if len(alpha_str) >= 4:
            vowels = sum(ch in "aeiouy" for ch in alpha_str)
            if vowels == 0 or re.match(r"^(.)\1{3,}$", alpha_str):
                return True
            # Check consonant clusters PER WORD (never across stripped spaces, so valid phrases
            # like "strength training" or "health plan" are never flagged as gibberish).
            words = re.findall(r"[a-z]+", text.lower())
            if words:
                gibberish_words = [
                    w
                    for w in words
                    if re.search(r"[bcdfghjklmnpqrstvwxz]{6,}", w)
                    or (len(w) >= 4 and not any(v in w for v in "aeiouy"))
                ]
                # Only treat as gibberish when the majority of words look like keyboard mash
                if len(gibberish_words) == len(words) or (
                    len(words) <= 2 and any(re.search(r"[bcdfghjklmnpqrstvwxz]{7,}", w) for w in words)
                ):
                    return True
    return False


def rule_based_detect(ctx: dict[str, Any], labels: list[str] | None = None) -> dict[str, Any]:
    """Stage 2: High-precision multilingual rule detection with conflict & noise guards."""
    active_labels = list(labels or DEFAULT_LABELS)
    raw_q = ctx["raw_query"]
    if is_out_of_domain_request(raw_q):
        return {
            "matched": False,
            "intent": None,
            "confidence": 0.0,
            "conflict": False,
            "is_invalid_or_greeting": True,
            "is_out_of_domain": True,
            "soft_scores": np.zeros(len(active_labels), dtype=np.float32),
        }
    if is_gibberish_or_non_text(raw_q) or _BARE_GREETING_RE.match(raw_q):
        return {
            "matched": False,
            "intent": None,
            "confidence": 0.0,
            "conflict": False,
            "is_invalid_or_greeting": True,
            "is_out_of_domain": False,
            "soft_scores": np.zeros(len(active_labels), dtype=np.float32),
        }

    has_policy_guard = bool(_POLICY_QUESTION_GUARD_RE.search(raw_q))
    has_cond_action = bool(_CONDITIONAL_ACTION_RE.search(raw_q))
    is_indirect_rec = bool(_INDIRECT_REC_RE.search(raw_q)) and not bool(_INDIRECT_REC_EXCLUSION_RE.search(raw_q))
    hard_hits: list[str] = []
    soft_hits: list[str] = []
    soft_scores = np.zeros(len(active_labels), dtype=np.float32)

    for idx, label in enumerate(active_labels):
        hard_re = _HARD_RULES.get(label)
        soft_re = _SOFT_CUES.get(label)
        raw_hard = bool(hard_re.search(raw_q)) if hard_re else False
        if label == "recommendation system" and is_indirect_rec:
            raw_hard = True
        raw_soft = raw_hard or (bool(soft_re.search(raw_q)) if soft_re else False)

        if label == "agent":
            is_hard = raw_hard and not has_policy_guard and not has_cond_action
            is_soft = raw_soft and not has_cond_action
        else:
            is_hard = raw_hard
            is_soft = raw_soft

        if is_hard:
            hard_hits.append(label)
            soft_scores[idx] = 1.0
        elif is_soft:
            soft_scores[idx] = 0.5
        if is_soft:
            soft_hits.append(label)

    conflict = len(soft_hits) >= 2
    if len(hard_hits) == 1 and not conflict and not ctx["is_continuation"]:
        return {
            "matched": True,
            "intent": hard_hits[0],
            "confidence": 0.95,
            "conflict": False,
            "is_invalid_or_greeting": False,
            "soft_scores": soft_scores,
        }

    return {
        "matched": False,
        "intent": None,
        "confidence": 0.0,
        "conflict": conflict,
        "is_invalid_or_greeting": False,
        "soft_scores": soft_scores,
    }
