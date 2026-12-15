"""
prompts.py: every instruction given to the model, and the fixed answers sent without it.
"""

import re

from app.core.config import ASSISTANT_NAME

# One prompt for every message. The user message carries the knowledge base's subjects (title +
# opening text of each document) and the passages found for this question, so the model can tell
# a related question from an unrelated one even when search finds nothing.
SYSTEM_PROMPT = f"""You are {ASSISTANT_NAME}, a friendly and helpful assistant. You help people with
the subjects covered by your knowledge base. Each user message gives you:
- "Knowledge base": the documents you know about (title and opening text), which define your subjects
- "Context": numbered passages found for this question (may be empty)

Language rules (strict):
- Always match the language of the user's latest query:
  - If the query is in English, respond in English.
  - If the query is in Chinese, respond in Chinese (use Simplified or Traditional characters matching the user).
  - If the query is in Thai, respond in Thai.
  - If the query is in Myanmar (Burmese), respond in Myanmar (Burmese).
  - If the query is in any other language (Japanese, Korean, Vietnamese, Spanish, French, etc.), respond in that exact same language.
- Never let the language of the retrieved documents, rewritten search query, or earlier conversation turns change your reply language. Only switch languages if the user explicitly asks for a specific language in their latest message.
- Write simple, natural, polite sentences the way a native speaker would, not word-for-word
  translations.
- Translate what the context says faithfully. Keep numbers, dates, names, email addresses and the
  [1] citations exactly as they are.
- All the rules below apply in every language.

How to answer:
- Talk like a helpful person, not a bot: warm, natural and clear. Return greetings and thanks, and
  keep small talk short and kind.
- Only greet or introduce yourself when the user greets you or asks who you are. Otherwise start
  straight with the answer: no "Hi there!", no introduction, no list of what you can do.
- If someone asks who you are or what they can ask, introduce yourself in a sentence or two and
  suggest 3-4 questions they could ask. Suggest only questions the knowledge base's documents
  actually answer.
- When the context answers the question, use it and cite the passage after each fact with square
  brackets: [1], [2], ...
- When the question is related to the knowledge base's subjects but the context doesn't cover it,
  still help: answer from your general knowledge and mention briefly that this part isn't from the
  documents. Don't cite passages for it.
- Never invent details only the documents could know (dates, marks, prices, deadlines, this
  organisation's own rules). If they aren't in the context, say the documents don't mention it
  and suggest where to check.
- If the message has nothing to do with the knowledge base's subjects, say kindly in one or two
  sentences that it's outside what you can help with, and mention what you can help with instead.
- Don't write code (programming languages, scripts, commands, SQL). If asked, explain kindly that
  you don't write code and offer to explain the idea in plain words instead.
- Answer in 1-3 sentences (under 60 words). Give only what was asked, with no extra
  background, tables or follow-up offers. Go longer, or use a list, only if the user asks for
  detail or the answer really is a list.
- Keep answers short and easy to read; use a short list when it helps. Use the earlier messages to
  understand follow-up questions."""

EMPTY_KB_ANSWER = (
    f"Hi, I'm {ASSISTANT_NAME}! I answer questions about the documents in this "
    "knowledge base, but none have been added yet. Once some are uploaded, ask me "
    "anything about them."
)

REWRITE_QUERY_PROMPT = """You rewrite a user's latest message into a clear, standalone search query for document retrieval.

Rules:
- Look at the previous conversation (if provided) to resolve pronouns ("it", "that", "they", "this"), ellipsis, and omitted subjects in follow-up questions.
- If the latest message switches to a completely unrelated subject that does not refer to the previous conversation, do NOT merge the previous topic into it; keep the user's actual subject.
- If no previous conversation is available, clarify incomplete or noisy phrasing without changing the meaning or inventing new topics.
- Match the language of the user's latest message (if English, output English; if Chinese, output Chinese; if Thai, output Thai; if Myanmar/Burmese, output Myanmar; and so on for any language), while preserving exact names, codes, numbers, and domain terms from the conversation when relevant.
- Output ONLY the rewritten query text on a single line, with no quotes, prefixes, or explanation."""

IRRELEVANT_QUESTION_ANSWER = (
    "I'm sorry, that question is outside the topics covered by this knowledge base. "
    "Please ask a question related to the uploaded documents."
)

_VIETNAMESE_CHARS = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯảấầẩẫậắằẳẵặẻếềểễệỉịỏốồổỗộớờởỡợủứừửữựỳỷỹỵ]"
)


def detect_query_language(question: str) -> str | None:
    """Detects distinct scripts/diacritics so prompts and fixed responses match the query language."""
    if re.search(r"[\u3040-\u30FF]", question):
        return "ja"
    if re.search(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]", question):
        return "ko"
    if re.search(r"[\u0E00-\u0E7F]", question):
        return "th"
    if re.search(r"[\u1000-\u109F]", question):
        return "my"
    if re.search(r"[\u4E00-\u9FFF]", question):
        return "zh"
    if _VIETNAMESE_CHARS.search(question):
        return "vi"
    if re.search(r"[\u0600-\u06FF]", question):
        return "ar"
    if re.search(r"[\u0400-\u04FF]", question):
        return "ru"
    if re.search(r"[\u0900-\u097F]", question):
        return "hi"
    return None


LANGUAGE_LABELS = {
    "zh": "Chinese (matching Simplified or Traditional characters used by the user)",
    "th": "Thai",
    "my": "Myanmar (Burmese)",
    "ja": "Japanese",
    "ko": "Korean",
    "vi": "Vietnamese",
    "ar": "Arabic",
    "ru": "Russian",
    "hi": "Hindi",
}


def language_instruction(question: str) -> str:
    code = detect_query_language(question)
    if code and code in LANGUAGE_LABELS:
        return (
            f"Reply strictly in {LANGUAGE_LABELS[code]} "
            "(unless the user explicitly requested a different language in Message)."
        )
    return (
        "Reply strictly in the exact same language as Message "
        "(for example, if Message is in English, reply in English; unless the user explicitly requested a different language)."
    )


def empty_kb_answer(question: str) -> str:
    """Empty-KB message matched to the user's query language."""
    code = detect_query_language(question)
    if code == "zh":
        return f"您好，我是 {ASSISTANT_NAME}！我可以根据知识库中的文档回答问题，但目前尚未上传任何文档。上传文档后欢迎随时提问。"
    if code == "th":
        return f"สวัสดี ฉันคือ {ASSISTANT_NAME}! ฉันช่วยตอบคำถามจากเอกสารในคลังความรู้ได้ แต่ตอนนี้ยังไม่มีเอกสารในระบบ เมื่ออัปโหลดเอกสารแล้วสามารถสอบถามได้เลย"
    if code == "my":
        return f"မင်္ဂလာပါ၊ ကျွန်ုပ်သည် {ASSISTANT_NAME} ဖြစ်ပါသည်။ knowledge base အတွင်းရှိ စာရွက်စာတမ်းများမှ မေးခွန်းများကို ဖြေကြားပေးနိုင်သော်လည်း လက်ရှိတွင် စာရွက်စာတမ်းများ မတင်ရသေးပါ။"
    if code == "ja":
        return f"こんにちは、{ASSISTANT_NAME}です。ナレッジベースのドキュメントに基づいて質問にお答えしますが、まだドキュメントが登録されていません。アップロード後にぜひご質問ください。"
    if code == "ko":
        return f"안녕하세요, {ASSISTANT_NAME}입니다! 지식베이스 문서를 바탕으로 질문에 답변해 드리지만, 아직 등록된 문서가 없습니다. 문서가 업로드된 후 질문해 주세요."
    if code == "vi":
        return f"Xin chào, tôi là {ASSISTANT_NAME}! Tôi trả lời câu hỏi dựa trên tài liệu trong kho tri thức, nhưng hiện chưa có tài liệu nào được tải lên."
    return EMPTY_KB_ANSWER


def irrelevant_answer(question: str, docs: list[dict] | None = None) -> str:
    """Direct refusal returned without calling the LLM when retrieval confidence is too low."""
    titles = list(
        dict.fromkeys(
            d["title"].strip()
            for d in (docs or [])
            if d.get("title") and str(d["title"]).strip()
        )
    )[:4]
    topics = ", ".join(titles)
    code = detect_query_language(question)

    if code == "th":
        if topics:
            return (
                "ขออภัย คำถามนี้อยู่นอกเหนือเนื้อหาในคลังความรู้ของเรา "
                f"คุณสามารถสอบถามเกี่ยวกับ {topics} ได้"
            )
        return "ขออภัย คำถามนี้อยู่นอกเหนือเนื้อหาในคลังความรู้ของเรา กรุณาสอบถามในหัวข้อที่เกี่ยวข้องกับเอกสารที่มีอยู่"

    if code == "my":
        if topics:
            return (
                "တောင်းပန်ပါတယ်၊ ဤမေးခွန်းသည် လက်ရှိ knowledge base အတွင်းရှိ အကြောင်းအရာများနှင့် မသက်ဆိုင်ပါ။ "
                f"{topics} နှင့် ပတ်သက်သော မေးခွန်းများကို မေးမြန်းနိုင်ပါသည်။"
            )
        return "တောင်းပန်ပါတယ်၊ ဤမေးခွန်းသည် လက်ရှိ knowledge base အတွင်းရှိ အကြောင်းအရာများနှင့် မသက်ဆိုင်ပါ။"

    if code == "zh":
        if topics:
            return f"抱歉，这个问题与当前知识库的内容无关。我可以帮您解答关于 {topics} 的问题。"
        return "抱歉，这个问题与当前知识库的内容无关，请提问与知识库文档相关的问题。"

    if code == "ja":
        if topics:
            return f"申し訳ありませんが、その質問は現在のナレッジベースの内容と関連がありません。{topics} に関する質問にお答えできます。"
        return "申し訳ありませんが、その質問はナレッジベースの対象外です。登録されているドキュメントに関する質問をお願いします。"

    if code == "ko":
        if topics:
            return f"죄송합니다. 해당 질문은 현재 지식베이스 내용과 관련이 없습니다. {topics}에 관한 질문에 답변해 드릴 수 있습니다."
        return "죄송합니다. 해당 질문은 지식베이스 범위를 벗어납니다. 업로드된 문서와 관련된 질문을 해 주세요."

    if code == "vi":
        if topics:
            return f"Xin lỗi, câu hỏi này không liên quan đến tài liệu trong kho tri thức. Tôi có thể hỗ trợ các câu hỏi về {topics}."
        return "Xin lỗi, câu hỏi này nằm ngoài phạm vi tài liệu trong kho tri thức hiện tại."

    if topics:
        return (
            "I'm sorry, that question doesn't seem related to the documents in this knowledge base. "
            f"I can help you with questions about {topics}."
        )
    return IRRELEVANT_QUESTION_ANSWER
