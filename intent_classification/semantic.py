"""Stage 3 semantic scorer — Voyage AI `voyage-4` linear head + top-k multilingual anchor matcher."""

from __future__ import annotations

import csv
import json
import logging
import threading
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np

from .context import DEFAULT_LABELS, LANGUAGES

logger = logging.getLogger("cortex.intent.semantic")

SEED = 42
VAL_SPLIT = 0.2
ANCHORS_PER_LABEL_LANG = 20

_CLASS_ANCHOR_DESCRIPTIONS: dict[str, list[str]] = {
    "policy questions": [
        "Questions about store return policy, refund timeline, warranty coverage, shipping fees, payment rules, or uncertainty about whether an action is allowed.",
        "Questions about membership rules, cancellation policy, course enrollment terms, hotel check-in check-out times, booking fees, privacy policy, or business hours.",
        "สอบถามเงื่อนไขนโยบายร้านค้า การคืนสินค้า การขอคืนเงิน การรับประกัน ค่าจัดส่ง หรือไม่แน่ใจว่าตามกฎทำได้หรือไม่",
        "咨询店铺退换货政策、退款到账时间、官方保修范围、运费包邮规则，或不确定某种情况按规定能不能退换",
        "ဆိုင်၏ ပစ္စည်းပြန်လဲလှယ်ခြင်း၊ ငွေပြန်အမ်းခြင်း၊ အာမခံစည်းကမ်းချက်၊ ပို့ဆောင်ခနှင့် စည်းမျဉ်းအရ ခွင့်ပြုမပြု မသေချာ၍ မေးမြန်းခြင်း",
    ],
    "recommendation system": [
        "Asking for product recommendations, gift ideas, comparisons, or expressing indecision / choice paralysis and asking the assistant to pick or choose something for them.",
        "Asking for recommendations on fitness courses, training programs, classes, hotels, rooms, restaurants, services, memberships, software plans, or events matching goals or budget.",
        "ขอคำแนะนำเลือกซื้อสินค้า ของขวัญ ซีรีส์ ร้านอาหาร หรือเลือกไม่ถูก คิดไม่ออก ตัดสินใจไม่ได้ อยากให้ช่วยเลือกให้สักอย่าง",
        "请求推荐商品礼物电影餐厅，或者表达选择困难、不知道买什么吃什么好、纠结拿不定主意、让助手帮忙挑选拍板",
        "ပစ္စည်း၊ လက်ဆောင်၊ ရုပ်ရှင်၊ စားသောက်ဆိုင် ညွှန်းပေးရန် သို့မဟုတ် ဘာရွေးရမှန်းမသိ ဝေခွဲမရဖြစ်၍ တစ်ခုခု ရွေးချယ်ဆုံးဖြတ်ပေးရန် တောင်းဆိုခြင်း",
    ],
    "agent": [
        "Direct or situational command asking the assistant to execute an action on the user's account, order, cart, schedule, email, bill, or support ticket.",
        "Direct command to book a class, reserve a hotel room, cancel a membership or subscription, reschedule an appointment, or update account billing details.",
        "คำสั่งทางตรงหรือทางอ้อมให้ดำเนินการแทนในระบบ เช่น ยกเลิกออเดอร์ เลือกขนส่ง เช็กพัสดุ เลื่อนนัด ส่งอีเมล แก้ตะกร้า ชำระบิล หรือเปิดเคส",
        "直接或间接要求助手代为执行账户与订单操作：取消订单、选择快递发货、查物流、改期会议、转发邮件、增删购物车、缴费或报修",
        "အော်ဒါပယ်ဖျက်ခြင်း၊ ပို့ဆောင်နည်းရွေး၍အတည်ပြုခြင်း၊ ပါဆယ်စစ်ခြင်း၊ ရက်ချိန်းရွှေ့ခြင်း၊ အီးမေးလ်ပို့ခြင်း၊ ဘေလ်ဆောင်ခြင်းတို့ကို ဆောင်ရွက်ပေးရန် စေခိုင်းခြင်း",
    ],
}

_INDIRECT_CLASS_ANCHORS: dict[str, list[str]] = {
    "policy questions": [
        "I don't know how returns work here if I already threw away the box",
        "bought the wrong size on sale yesterday, am I stuck with it?",
        "can I pause or cancel my gym membership without paying a penalty fee?",
        "what is the refund policy if I drop a course after the first week?",
        "what time is hotel check-in and do you allow late checkout?",
        "ไม่รู้ว่าถ้าแกะซีลพลาสติกออกแล้ว ยังส่งเคลมหรือขอคืนเงินได้อยู่มั้ย",
        "เผลอสั่งผิดสีแต่ร้านยังไม่ส่ง แบบนี้ต้องเสียค่าธรรมเนียมอะไรหรือเปล่า",
        "不太清楚凑单满减买的东西如果只退一件是怎么算退款的",
        "不小心把保修卡弄丢了，光凭电子订单还能免费修吗",
        "ဘောင်ချာပျောက်သွားရင် ပြန်လဲလို့ ရသေးလား မသေချာလို့ပါ",
        "လျှော့ဈေးနဲ့ ဝယ်ထားတာ ဆိုဒ်မတော်ရင် ပြန်ပို့လို့ ရပါ့မလား မသိဘူး",
    ],
    "recommendation system": [
        "I don't know what to choose, can you choose something for me?",
        "too many options and my brain is fried, surprise me with something good",
        "recommend a beginner fitness or strength training course under $100",
        "which yoga class or workout program is best for flexibility?",
        "suggest a family-friendly hotel room or service plan within my budget",
        "เลือกไม่ถูกเลย ไม่รู้จะเอาอันไหนดี ช่วยเคาะเลือกให้สักอันหน่อย",
        "คิดไม่ออกเลยว่าจะซื้ออะไรดี แล้วแต่คุณเลย เอาที่คุ้มๆ",
        "完全不知道买啥好，选择困难症犯了，你直接帮我挑一个吧",
        "这两款纠结半天拿不定主意，换作是你你会选哪个",
        "ဘာယူရမှန်းတောင် မသိတော့ဘူး ကောင်းမယ့်ဟာ တစ်ခုပဲ ရွေးပေးလိုက်ပါ",
        "ဒီနှစ်ခုထဲက ဘယ်ဟာဆွဲရမလဲ ဝေခွဲမရဖြစ်နေတယ် မင်းဆိုရင် ဘာယူမလဲ",
    ],
    "agent": [
        "pick the cheapest shipping method on my open order and lock it in",
        "I'm running 15 minutes late for my 2pm call, push it back to 2:30",
        "cancel my monthly gym membership right now and stop billing my card",
        "book the Saturday morning yoga class for me and send confirmation",
        "เลือกขนส่งที่ถูกสุดให้ออเดอร์เมื่อกี้แล้วกดยืนยันให้เลย",
        "เปลี่ยนใจไม่เอารองเท้าคู่นั้นในตะกร้าแล้ว เอาออกให้ที",
        "帮我选最便宜的快递方式把刚下那单发了",
        "懒得再等预售了，直接把那笔单子撤回退掉吧",
        "ပို့ခအသက်သာဆုံးနည်းကို ရွေးပြီး ခုနကအော်ဒါကို အတည်ပြုပေးလိုက်ပါ",
        "စောင့်ရတာ ကြာလွန်းလို့ အဲဒီအော်ဒါကို ပယ်ဖျက်ပေးလိုက်တော့",
    ],
}


def _l2_normalize(mat: object) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def _load_train_split_from_csv(
    csv_path: Path | None,
    labels: list[str],
) -> tuple[list[str], np.ndarray, list[str]]:
    if csv_path is None or not csv_path.is_file():
        return [], np.array([], dtype=np.int32), []
    sentences: list[str] = []
    label_ids: list[int] = []
    langs: list[str] = []
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                lbl = (row.get("label") or "").strip()
                text = (row.get("text") or "").strip()
                lang = (row.get("language") or row.get("lang") or "en").strip()
                if text and lbl in label_to_idx:
                    sentences.append(text)
                    label_ids.append(label_to_idx[lbl])
                    langs.append(lang)
    except OSError as exc:
        logger.warning("Could not read training CSV '%s' for semantic anchors: %s", csv_path, exc)
        return [], np.array([], dtype=np.int32), []

    split = int(len(sentences) * (1.0 - VAL_SPLIT))
    return (
        sentences[:split],
        np.array(label_ids[:split], dtype=np.int32),
        langs[:split],
    )


class VoyageSemanticMatcher:
    """Multilingual semantic scorer combining a `voyage-4` linear classifier head + top-k anchor similarity."""

    def __init__(
        self,
        *,
        labels: list[str] | None = None,
        training_csv_path: Path | None = None,
        voyage_api_key: str | None = None,
        voyage_model: str = "voyage-4",
        voyage_dim: int = 512,
        semantic_temp: float = 0.06,
        semantic_top_k: int = 5,
        local_embedder: Callable[[list[str]], np.ndarray] | None = None,
        max_cache_size: int = 2048,
        timeout_s: float = 20.0,
    ) -> None:
        self.labels = list(labels or DEFAULT_LABELS)
        self.training_csv_path = Path(training_csv_path) if training_csv_path else None
        self.voyage_api_key = voyage_api_key or ""
        self.voyage_model = voyage_model
        self.voyage_dim = voyage_dim if voyage_dim in (256, 512, 1024, 2048) else 512
        self.semantic_temp = semantic_temp
        self.semantic_top_k = semantic_top_k
        self._local_embedder = local_embedder
        self._max_cache_size = max(64, max_cache_size)
        self._timeout_s = timeout_s

        self._anchor_texts: list[str] = []
        self._anchor_matrix: np.ndarray | None = None
        self._anchor_labels: np.ndarray | None = None
        self._head_W: np.ndarray | None = None
        self._head_b: np.ndarray | None = None
        self._head_scale = 12.0
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.using_voyage = False
        self._initialized = False
        self._lock = threading.Lock()

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def _build_anchor_corpus(self) -> tuple[list[str], np.ndarray]:
        texts: list[str] = []
        label_ids: list[int] = []
        rng = np.random.default_rng(SEED)
        x_train, y_train, lang_train = _load_train_split_from_csv(self.training_csv_path, self.labels)

        for lbl_idx, label in enumerate(self.labels):
            for desc in _CLASS_ANCHOR_DESCRIPTIONS.get(label, []):
                texts.append(desc)
                label_ids.append(lbl_idx)
            for ind in _INDIRECT_CLASS_ANCHORS.get(label, []):
                texts.append(ind)
                label_ids.append(lbl_idx)

            if x_train:
                for lg in LANGUAGES:
                    candidates = [
                        s
                        for s, y_idx, s_lg in zip(x_train, y_train, lang_train)
                        if y_idx == lbl_idx and s_lg == lg
                    ]
                    if candidates:
                        take = min(ANCHORS_PER_LABEL_LANG, len(candidates))
                        chosen_idx = rng.choice(len(candidates), size=take, replace=False)
                        for i in chosen_idx:
                            texts.append(candidates[int(i)])
                            label_ids.append(lbl_idx)

        return texts, np.array(label_ids, dtype=np.int32)

    def _fit_semantic_classifier(self) -> None:
        assert self._anchor_matrix is not None and self._anchor_labels is not None
        X = self._anchor_matrix
        n_samples, dim = X.shape
        n_classes = len(self.labels)
        Y = np.eye(n_classes, dtype=np.float32)[self._anchor_labels]

        W = np.zeros((dim, n_classes), dtype=np.float32)
        b = np.zeros(n_classes, dtype=np.float32)
        scale = self._head_scale
        reg = 0.015
        lr = 0.20

        for _ in range(250):
            logits = scale * (X @ W) + b
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
            diff = (probs - Y) / n_samples
            grad_W = scale * (X.T @ diff) + reg * W
            grad_b = np.sum(diff, axis=0)
            W -= lr * grad_W
            b -= lr * grad_b

        self._head_W = W
        self._head_b = b

    def _embed_via_voyage(self, texts: list[str]) -> np.ndarray:
        if not self.voyage_api_key:
            raise RuntimeError("VOYAGE_API_KEY is not set")

        all_vecs: list[list[float]] = []
        batch_size = 96

        try:
            import voyageai

            client = voyageai.Client(api_key=self.voyage_api_key)
            for start in range(0, len(texts), batch_size):
                batch = list(texts[start : start + batch_size])
                res = client.embed(batch, model=self.voyage_model, output_dimension=self.voyage_dim)
                all_vecs.extend(res.embeddings)
            return _l2_normalize(all_vecs)
        except ImportError:
            pass

        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            payload = json.dumps(
                {
                    "input": batch,
                    "model": self.voyage_model,
                    "output_dimension": self.voyage_dim,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.voyageai.com/v1/embeddings",
                data=payload,
                headers={
                    "Authorization": f"Bearer {self.voyage_api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "CortexIntentClassifier/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            ordered = sorted(body["data"], key=lambda item: item["index"])
            all_vecs.extend(item["embedding"] for item in ordered)

        return _l2_normalize(all_vecs)

    def _embed_via_local(self, texts: list[str]) -> np.ndarray:
        if self._local_embedder is None:
            raise RuntimeError("Local penultimate embedder is not configured.")
        return _l2_normalize(self._local_embedder(texts))

    def initialize(self) -> None:
        """Build anchor index and fit semantic head once (idempotent)."""
        with self._lock:
            if self._initialized:
                return
            self._anchor_texts, self._anchor_labels = self._build_anchor_corpus()
            if not self._anchor_texts:
                raise RuntimeError("Semantic anchor corpus is empty.")
            try:
                self._anchor_matrix = self._embed_via_voyage(self._anchor_texts)
                self.using_voyage = True
                logger.info(
                    "Initialized Voyage semantic matcher (%s, dim=%d, anchors=%d)",
                    self.voyage_model,
                    self.voyage_dim,
                    len(self._anchor_texts),
                )
            except Exception as exc:
                logger.warning(
                    "Voyage AI semantic embeddings unavailable (%s); falling back to local dense representations.",
                    type(exc).__name__,
                )
                self._anchor_matrix = self._embed_via_local(self._anchor_texts)
                self.using_voyage = False
            self._fit_semantic_classifier()
            self._initialized = True

    def _cache_put(self, key: str, vec: np.ndarray) -> None:
        self._query_cache[key] = vec
        self._query_cache.move_to_end(key)
        while len(self._query_cache) > self._max_cache_size:
            self._query_cache.popitem(last=False)

    def _get_query_vector(self, text: str) -> np.ndarray:
        if not self._initialized:
            self.initialize()

        with self._lock:
            cached = self._query_cache.get(text)
            if cached is not None:
                self._query_cache.move_to_end(text)
                return cached
            use_voyage = self.using_voyage

        if use_voyage:
            try:
                vec = self._embed_via_voyage([text])[0]
            except Exception as exc:
                logger.warning(
                    "Voyage AI query embedding failed (%s); switching semantic matcher to local fallback.",
                    type(exc).__name__,
                )
                with self._lock:
                    self.using_voyage = False
                    self._anchor_matrix = self._embed_via_local(self._anchor_texts)
                    self._fit_semantic_classifier()
                    self._query_cache.clear()
                vec = self._embed_via_local([text])[0]
        else:
            vec = self._embed_via_local([text])[0]

        with self._lock:
            self._cache_put(text, vec)
        return vec

    def score_with_vector(self, text: str) -> tuple[np.ndarray, float, np.ndarray | None]:
        """Return (semantic_class_probs, peak_cosine_similarity, voyage_query_vector_or_none)."""
        q_vec = self._get_query_vector(text)
        with self._lock:
            assert self._head_W is not None and self._head_b is not None
            assert self._anchor_matrix is not None and self._anchor_labels is not None
            head_W = self._head_W
            head_b = self._head_b
            anchor_matrix = self._anchor_matrix
            anchor_labels = self._anchor_labels
            used_voyage = self.using_voyage

        head_logits = self._head_scale * (q_vec @ head_W) + head_b
        head_logits = head_logits - np.max(head_logits)
        exp_head = np.exp(head_logits)
        p_head = exp_head / np.sum(exp_head)

        sims = anchor_matrix @ q_vec
        class_sims = np.zeros(len(self.labels), dtype=np.float32)
        for c in range(len(self.labels)):
            c_scores = sims[anchor_labels == c]
            top_k = min(self.semantic_top_k, len(c_scores))
            class_sims[c] = float(np.mean(np.sort(c_scores)[-top_k:]))

        knn_logits = (class_sims - np.max(class_sims)) / self.semantic_temp
        exp_knn = np.exp(knn_logits)
        p_knn = exp_knn / np.sum(exp_knn)

        probs = (0.60 * p_head + 0.40 * p_knn).astype(np.float32)
        probs /= np.sum(probs)
        reusable_vec = q_vec if (used_voyage and q_vec.shape == (self.voyage_dim,)) else None
        return probs, float(np.max(class_sims)), reusable_vec

    def score(self, text: str) -> tuple[np.ndarray, float]:
        """Return (semantic_class_probs, peak_cosine_similarity) for a query string."""
        probs, max_sim, _ = self.score_with_vector(text)
        return probs, max_sim

    def close(self) -> None:
        with self._lock:
            self._query_cache.clear()
            self._anchor_matrix = None
            self._head_W = None
            self._head_b = None
            self._initialized = False
