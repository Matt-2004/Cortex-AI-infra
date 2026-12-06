"""
query.py: understanding the question before searching.

RECEIVES  the question and its embedding
RETURNS
  is_about_assistant(question, embedding)  True for "who are you?", "what can I ask?", "hi", ...
                                           (by wording, or embedding similarity >= ABOUT_SIMILARITY
                                           to example phrasings); these skip retrieval
"""

import re

from app.core.clients import embed_model
from app.core.config import ABOUT_SIMILARITY

ABOUT_PATTERN = re.compile(r"""
      ^\W*(hi|hello|hey|yo|good\s+(morning|afternoon|evening)|thanks?|thank\s+you|help)\W*$
    | \bwho\s+(are|r)\s+(you|u)\b | \bwhat\s+are\s+you\b | \bintroduce\s+yourself\b
    | \bwhat\s+(can|could|should|do)\s+i\s+ask\b | \bwhat\s+(kind|kinds|sort|type|types)\s+of\s+questions\b
    | \bwhat\s+can\s+you\s+(do|help|answer)\b | \bhow\s+can\s+you\s+help\b
    | \bwhat\s+(do\s+you\s+know|topics|documents|subjects)\b
""", re.X | re.I)
ABOUT_EXAMPLES = [
    "Who are you?", "What are you?", "What can you do?", "What can I ask you?",
    "What kind of questions can I ask?", "What topics can you help with?", "How can you help me?",
    "What do you know about?", "What documents do you have?", "Hello", "Hi there", "Thank you",
    # Thai
    "สวัสดี", "ขอบคุณ", "คุณคือใคร", "คุณช่วยอะไรได้บ้าง", "ฉันถามอะไรได้บ้าง",
    # Chinese
    "你好", "谢谢", "你是谁?", "你能做什么?", "我可以问什么问题?",
    # Myanmar
    "မင်္ဂလာပါ", "ကျေးဇူးတင်ပါတယ်", "မင်းက ဘယ်သူလဲ", "ဘာတွေ ကူညီပေးနိုင်လဲ", "ဘာတွေ မေးလို့ရလဲ",
]
_about_vectors: list | None = None   # embeddings of ABOUT_EXAMPLES, made on first use


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / ((sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5) or 1.0)


async def is_about_assistant(question: str, embedding: list) -> bool:
    global _about_vectors
    if ABOUT_PATTERN.search(question):
        return True
    if _about_vectors is None:
        # embedded as questions, like the user's: that also matches them in other languages
        _about_vectors = await embed_model._aembed(ABOUT_EXAMPLES, input_type="query")
    return max(_cosine(embedding, v) for v in _about_vectors) >= ABOUT_SIMILARITY
