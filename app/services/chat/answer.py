"""
answer.py: the answer pipeline, streamed as Server-Sent Events.

RECEIVES  organization_id, question, top_k, history (earlier ChatTurns, oldest first), session_id
RETURNS   async generator of SSE strings, in this order:
            event: sources  [{"n", "node_id", "document_id", "page", "title", "rrf", "dense", "sparse", "text"}, ...]
            event: token    {"text": "..."}   repeated
            event: done     {}
            event: error    {"message": "..."}  instead of the rest, if something fails
FLOW
  1. empty knowledge base -> fixed friendly message, model not called
  2. small talk / about the assistant ("hi", "who are you?") -> no search, sources [], model replies
  3. initial hybrid search + confidence score:
     - confidence < VERY_LOW_CONFIDENCE_SCORE -> skip rewrite, directly return irrelevant-question message
     - VERY_LOW_CONFIDENCE_SCORE <= confidence < REWRITE_CONFIDENCE_SCORE -> look up previous context
       from in-memory store, rewrite query, and run the retrieval pipeline again
     - if no relevant passages remain (< MIN_DENSE_SCORE) -> directly return irrelevant-question message
  4. stream the answer from retrieved passages + conversation context, and save the turn in memory
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from app.core import config

if TYPE_CHECKING:
    from app.services.website_ingestion_service import WebsiteIngestionService

from app.core.clients import GROQ_EXTRA, embed_model, groq_client
from app.core.config import (
    GROQ_LLM_MODEL,
    REWRITE_CONFIDENCE_SCORE,
    VERY_LOW_CONFIDENCE_SCORE,
)
from app.core.logs import log
from app.services.chat import memory
from app.services.chat.prompts import (
    SYSTEM_PROMPT,
    empty_kb_answer,
    irrelevant_answer,
    language_instruction,
)
from app.services.documents import knowledge_base
from app.services.retrieval.query import ABOUT_PATTERN, is_about_assistant, rewrite_query
from app.services.retrieval.search import search_with_confidence


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_llm_text(messages: list, limit_token: int = 1024):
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
            yield text.translate(CITATION_BRACKETS)


async def stream_llm(messages: list, limit_token: int = 1024):
    async for text in stream_llm_text(messages, limit_token=limit_token):
        yield sse("token", {"text": text})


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
        **{key: node.metadata[key] for key in ("website_id", "source_url") if key in node.metadata},
    }


def user_message(
    question: str,
    docs: list[dict],
    hits: list,
    rewritten_query: str | None = None,
) -> str:
    subjects = "\n".join(f"- {d['title']}: {d['text']}" for d in docs)
    context = "\n\n".join(
        f"[{n}] {h['node'].get_content()}" for n, h in enumerate(hits, 1)
    )
    rewrite_line = (
        f"Rewritten search query: {rewritten_query}\n\n"
        if rewritten_query and rewritten_query != question
        else ""
    )
    return (
        f"Knowledge base:\n{subjects}\n\n"
        f"Context:\n{context or '(no passages found for this message)'}\n\n"
        f"{rewrite_line}"
        f"Message: {question}\n\n"
        f"Language requirement: {language_instruction(question)}"
    )


async def answer_stream(
    organization_id: str,
    question: str,
    top_k: int = 4,
    history: list | None = None,
    session_id: str | None = None,
    *,
    websites: WebsiteIngestionService | None = None,
    query_vector: list[float] | None = None,
):
    history = history or []
    try:
        uploads = await knowledge_base.overview(organization_id) if config.PG_DSN else []
        web_docs = await websites.organization_overview(organization_id) if websites else []
        docs = uploads + web_docs
        if not docs:
            yield sse("sources", [])
            yield sse("token", {"text": empty_kb_answer(question)})
            yield sse("done", {})
            return

        context_turns = memory.get_context(
            organization_id, session_id=session_id, fallback_history=history, limit=6
        )

        async def search(query: str, document_vector: list | None):
            return await search_with_confidence(
                organization_id, query, document_vector, k=top_k,
                websites=websites if web_docs else None,
            )

        if uploads:
            if query_vector is not None and len(query_vector) == config.EMBED_DIM:
                embedding = list(query_vector)
            else:
                embedding = await embed_model.aget_query_embedding(question)
        else:
            embedding = None
        hits = []
        rewritten_question = None

        about = (await is_about_assistant(question, embedding) if embedding is not None
                 else bool(ABOUT_PATTERN.search(question)))
        if not about:
            hits, confidence = await search(question, embedding)
            log.info("initial retrieval confidence=%.3f", confidence)

            # Very low confidence: skip query rewrite and return irrelevant response immediately.
            if confidence < VERY_LOW_CONFIDENCE_SCORE:
                log.info(
                    "very low retrieval confidence (%.3f < %.3f): returning irrelevant response",
                    confidence,
                    VERY_LOW_CONFIDENCE_SCORE,
                )
                yield sse("sources", [])
                yield sse("token", {"text": irrelevant_answer(question, docs)})
                yield sse("done", {})
                return

            # Lower confidence: look up previous context from memory, rewrite query, and re-run retrieval.
            if confidence < REWRITE_CONFIDENCE_SCORE:
                candidate = await rewrite_query(
                    question,
                    organization_id=organization_id,
                    session_id=session_id,
                    history=history,
                )
                if candidate and candidate.strip() != question.strip():
                    rewritten_question = candidate.strip()
                    rewritten_embedding = (await embed_model.aget_query_embedding(rewritten_question)
                                           if uploads else None)
                    new_hits, new_confidence = await search(rewritten_question, rewritten_embedding)
                    log.info(
                        "post-rewrite retrieval confidence=%.3f (was %.3f)",
                        new_confidence,
                        confidence,
                    )
                    if new_hits:
                        hits = new_hits
                        confidence = new_confidence
                    elif not hits:
                        confidence = new_confidence

            # If neither initial nor rewritten query reached MIN_DENSE_SCORE, treat as irrelevant.
            if not hits:
                log.info(
                    "no relevant passages found (confidence=%.3f): returning irrelevant response",
                    confidence,
                )
                yield sse("sources", [])
                yield sse("token", {"text": irrelevant_answer(question, docs)})
                yield sse("done", {})
                return

        yield sse("sources", [source_info(n, h) for n, h in enumerate(hits, 1)])

        earlier = [{"role": t["role"], "content": t["content"][:1000]} for t in context_turns[-6:]]
        collected_tokens: list[str] = []
        async for text in stream_llm_text(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                *earlier,
                {
                    "role": "user",
                    "content": user_message(question, docs, hits, rewritten_query=rewritten_question),
                },
            ]
        ):
            collected_tokens.append(text)
            yield sse("token", {"text": text})

        full_answer = "".join(collected_tokens).strip()
        if full_answer:
            memory.save_turn(
                organization_id,
                question,
                full_answer,
                session_id=session_id,
                seed_history=history,
            )

        yield sse("done", {})
    except (
        Exception
    ) as e:  # headers are already sent: report the failure inside the stream
        yield sse("error", {"message": f"{type(e).__name__}: {e}"})
