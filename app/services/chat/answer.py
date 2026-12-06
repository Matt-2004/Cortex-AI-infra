"""
answer.py: the answer pipeline, streamed as Server-Sent Events.

RECEIVES  organization_id, question, top_k, history (earlier ChatTurns, oldest first)
RETURNS   async generator of SSE strings, in this order:
            event: sources  [{"n", "node_id", "document_id", "page", "title", "rrf", "dense", "sparse", "text"}, ...]
            event: token    {"text": "..."}   repeated
            event: done     {}
            event: error    {"message": "..."}  instead of the rest, if something fails
FLOW
  1. empty knowledge base -> fixed friendly message, model not called
  2. small talk / about the assistant ("hi", "who are you?") -> no search, sources []
     otherwise: hybrid search with the question as typed
  3. the model always answers, from: knowledge-base subjects + passages found (maybe none) +
     the last 6 turns of history. It answers related questions (from the passages, or from general
     knowledge when they don't cover it) and kindly declines unrelated ones.
"""

import json

from app.core.clients import GROQ_EXTRA, embed_model, groq_client
from app.core.config import GROQ_LLM_MODEL
from app.services.documents import knowledge_base
from app.services.chat.prompts import EMPTY_KB_ANSWER, SYSTEM_PROMPT
from app.services.retrieval.query import is_about_assistant
from app.services.retrieval.search import hybrid_search


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_llm(messages: list, limit_token: int = 1024):
    stream = await groq_client.chat.completions.create(
        model=GROQ_LLM_MODEL,
        messages=messages,
        temperature=0.3,  # a little variation sounds less robotic
        max_completion_tokens=limit_token,  # includes gpt-oss thinking tokens
        stream=True,
        **GROQ_EXTRA,
    )
    async for chunk in stream:
        # only the answer text; gpt-oss thinking arrives in delta.reasoning and is not sent
        text = chunk.choices[0].delta.content if chunk.choices else None
        if text:
            # gpt-oss sometimes cites as 【1】; the frontend links [1]
            yield sse("token", {"text": text.translate(CITATION_BRACKETS)})


CITATION_BRACKETS = str.maketrans({"【": "[", "】": "]"})


def source_info(n: int, hit: dict) -> dict:
    node = hit["node"]
    return {
        "n": n,
        "node_id": node.node_id,
        "document_id": node.metadata.get("document_id"),
        "page": node.metadata.get("page_number"),
        "title": node.metadata.get("title") or node.metadata.get("file_name"),
        "rrf": round(hit["rrf"], 5),
        "dense": hit["dense"],
        "sparse": hit["sparse"],
        "text": node.get_content(),
    }


def user_message(question: str, docs: list[dict], hits: list) -> str:
    subjects = "\n".join(f"- {d['title']}: {d['text']}" for d in docs)
    context = "\n\n".join(
        f"[{n}] {h['node'].get_content()}" for n, h in enumerate(hits, 1)
    )
    return (
        f"Knowledge base:\n{subjects}\n\n"
        f"Context:\n{context or '(no passages found for this message)'}\n\n"
        f"Message: {question}"
    )


async def answer_stream(organization_id: str, question: str, top_k: int = 4, history: list | None = None):
    history = history or []
    try:
        docs = await knowledge_base.overview(organization_id)
        if not docs:
            yield sse("sources", [])
            yield sse("token", {"text": EMPTY_KB_ANSWER})
            yield sse("done", {})
            return

        embedding = await embed_model.aget_query_embedding(question)
        hits = []
        if not await is_about_assistant(question, embedding):
            hits = await hybrid_search(organization_id, question, embedding, k=top_k)
        yield sse("sources", [source_info(n, h) for n, h in enumerate(hits, 1)])

        earlier = [{"role": t.role, "content": t.content[:1000]} for t in history[-6:]]
        async for event in stream_llm(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                *earlier,
                {"role": "user", "content": user_message(question, docs, hits)},
            ]
        ):
            yield event
        yield sse("done", {})
    except (
        Exception
    ) as e:  # headers are already sent: report the failure inside the stream
        yield sse("error", {"message": f"{type(e).__name__}: {e}"})
