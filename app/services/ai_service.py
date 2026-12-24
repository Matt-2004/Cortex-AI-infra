"""
ai_service.py: unified AI orchestration layer connecting:
  1. Intent classification first (`IntentService`)
  2. Policy question -> Policy RAG retrieval (`PolicyRAGPipelineHandler`)
  3. Recommendation system -> Product/entity retrieval (`RecommendationPipelineHandler`)
  4. Agentic -> explicit `not_implemented` placeholder (`UnsupportedPipelineHandler`)
  5. Optional explicit web crawling (only when `crawl=True`)
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, UUID, uuid5

from app.core import config
from app.core.errors import ValidationServiceError
from app.core.logs import log
from app.services.chat.answer import answer_stream
from app.services.crawl_service import CrawlService
from app.services.documents import local_storage
from app.services.intent_service import IntentService
from app.services.recommendation_service import RecommendationService


class IntentPipelineHandler(Protocol):
    """Contract for downstream intent execution pipelines."""

    name: str
    implemented: bool

    async def execute(
        self,
        *,
        message: str,
        intent_result: dict[str, Any],
        organization_id: str | None = None,
        website_id: str | None = None,
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ...


class PolicyRAGPipelineHandler:
    """Routes policy questions to organization-scoped RAG (`public.document_chunks`)
    or website-scoped ingested document chunks (`ing_document_chunks`).
    """

    name = "policy_rag_pipeline"
    implemented = True

    def __init__(self, stream_fn=answer_stream, website_ingestion_service: Any | None = None) -> None:
        self._stream_fn = stream_fn
        self._website_ingestion_service = website_ingestion_service

    async def execute(
        self,
        *,
        message: str,
        intent_result: dict[str, Any],
        organization_id: str | None = None,
        website_id: str | None = None,
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        org_id = organization_id or (context.get("organization_id") if isinstance(context, dict) else None)
        top_k = 6
        if isinstance(context, dict) and context.get("top_k") is not None:
            top_k = max(1, min(10, int(context["top_k"])))

        # 1. Website-scoped ingested document vector index (when website_id is provided and no org_id)
        if not org_id and website_id and self._website_ingestion_service is not None:
            tenant_id = context.get("_tenant_id") if isinstance(context, dict) else None
            website_rec = self._website_ingestion_service.store.get_website(
                website_id,
                tenant_id=tenant_id,
            )
            if website_rec is not None and website_rec.capabilities.policy_question.get("ready"):
                res = await self._website_ingestion_service.retrieve_website_policy(
                    website_id,
                    tenant_id=tenant_id,
                    question=message,
                    top_k=top_k,
                )
                return {
                    "pipeline": self.name,
                    "status": "completed",
                    "implemented": True,
                    "message": None,
                    "data": res,
                }

        if not org_id:
            return {
                "pipeline": self.name,
                "status": "context_required",
                "implemented": True,
                "message": (
                    "organization_id (UUID) or an ingested website_id with indexed policy documents is required "
                    "to run tenant-isolated policy RAG retrieval."
                ),
                "data": None,
            }

        try:
            normalized_org_id = str(UUID(str(org_id)))
        except ValueError as exc:
            raise ValidationServiceError("organization_id must be a valid UUID.") from exc

        sources: list[dict[str, Any]] = []
        tokens: list[str] = []
        stream_error: str | None = None

        async for raw_event in self._stream_fn(
            normalized_org_id,
            message,
            top_k,
            [],
            session_id=session_id,
        ):
            event_name, payload = _parse_sse_chunk(raw_event)
            if event_name == "sources" and isinstance(payload, list):
                sources = payload
            elif event_name == "token" and isinstance(payload, dict):
                tokens.append(str(payload.get("text", "")))
            elif event_name == "error" and isinstance(payload, dict):
                stream_error = str(payload.get("message", "Policy RAG pipeline error"))

        if stream_error:
            return {
                "pipeline": self.name,
                "status": "error",
                "implemented": True,
                "message": stream_error,
                "data": None,
            }

        return {
            "pipeline": self.name,
            "status": "completed",
            "implemented": True,
            "message": None,
            "data": {
                "organization_id": normalized_org_id,
                "answer": "".join(tokens).strip(),
                "sources": sources,
            },
        }


class RecommendationPipelineHandler:
    """Routes recommendation queries to RecommendationService for product/entity retrieval."""

    name = "recommendation_pipeline"
    implemented = True

    def __init__(self, recommendation_service: RecommendationService) -> None:
        self._recommendation_service = recommendation_service

    async def execute(
        self,
        *,
        message: str,
        intent_result: dict[str, Any],
        organization_id: str | None = None,
        website_id: str | None = None,
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        top_k: int | None = None
        retrieval_mode = "hybrid_rerank"
        if isinstance(context, dict):
            if context.get("top_k") is not None:
                top_k = max(1, min(25, int(context["top_k"])))
            if isinstance(context.get("retrieval_mode"), str):
                retrieval_mode = context["retrieval_mode"]

        rec_data = await self._recommendation_service.recommend(
            message,
            website_id=website_id,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
        )
        return {
            "pipeline": self.name,
            "status": "completed",
            "implemented": True,
            "message": rec_data.get("message"),
            "data": rec_data,
        }


class UnsupportedPipelineHandler:
    """Explicit placeholder handler for pipelines that are not yet implemented."""

    implemented = False

    def __init__(self, *, name: str, canonical_intent: str) -> None:
        self.name = name
        self.canonical_intent = canonical_intent

    async def execute(
        self,
        *,
        message: str,
        intent_result: dict[str, Any],
        organization_id: str | None = None,
        website_id: str | None = None,
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "pipeline": self.name,
            "status": "not_implemented",
            "implemented": False,
            "message": (
                f"The '{self.canonical_intent}' pipeline ({self.name}) is not implemented "
                "in this orchestration service yet."
            ),
            "data": None,
        }


def _parse_sse_chunk(chunk: str) -> tuple[str | None, Any]:
    event_name: str | None = None
    data_lines: list[str] = []
    for line in (chunk or "").splitlines():
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
    if not data_lines:
        return event_name, None
    raw_data = "\n".join(data_lines)
    try:
        return event_name, json.loads(raw_data)
    except json.JSONDecodeError:
        return event_name, raw_data


class AIService:
    """Central AI orchestration service connecting intent classification and downstream pipelines."""

    def __init__(
        self,
        *,
        intent_service: IntentService,
        crawl_service: CrawlService,
        recommendation_service: RecommendationService | None = None,
        website_ingestion_service: Any | None = None,
        handlers: dict[str, IntentPipelineHandler] | None = None,
    ) -> None:
        self.intent_service = intent_service
        self.crawl_service = crawl_service
        self.recommendation_service = recommendation_service
        self.website_ingestion_service = website_ingestion_service

        default_rec_handler: IntentPipelineHandler = (
            RecommendationPipelineHandler(recommendation_service)
            if recommendation_service is not None
            else UnsupportedPipelineHandler(
                name="recommendation_pipeline",
                canonical_intent="recommendation",
            )
        )
        self.handlers: dict[str, IntentPipelineHandler] = handlers or {
            "policy": PolicyRAGPipelineHandler(website_ingestion_service=website_ingestion_service),
            "recommendation": default_rec_handler,
            "agentic": UnsupportedPipelineHandler(
                name="agentic_pipeline",
                canonical_intent="agentic",
            ),
        }

    async def _index_crawled_policy_local(
        self,
        *,
        crawl_result: dict[str, Any],
        organization_id: str | None,
    ) -> dict[str, Any]:
        """In local dev mode only, chunk & embed crawled page prose into local pgvector document_chunks."""
        if not organization_id:
            return {
                "indexed": False,
                "reason": "organization_id not provided; skipped policy vector indexing.",
            }
        if not config.LOCAL_STORAGE_ENABLED:
            return {
                "indexed": False,
                "reason": "Policy URL indexing is enabled in local dev mode (APP_ENV=local); production uses AWS SQS + S3.",
            }

        data = crawl_result.get("data") or {}
        main_content = data.get("main_content") or {}
        title = (main_content.get("title") or (data.get("page_metadata") or {}).get("title") or "").strip()
        text = (main_content.get("text") or "").strip()
        if not text:
            return {"indexed": False, "reason": "No readable prose text extracted from page."}

        final_url = crawl_result.get("final_url") or crawl_result.get("url") or "crawled-page"
        parsed = urlparse(final_url)
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{parsed.hostname or 'site'}{parsed.path or ''}").strip("_")
        file_name = f"{slug[:80] or 'crawled_page'}.md"

        markdown_parts = [f"# {title}\n" if title else "", f"Source URL: {final_url}\n\n", text]
        payload_bytes = "".join(markdown_parts).encode("utf-8")

        # Deterministic document UUID per (organization_id, final_url) so re-crawls replace chunks idempotently
        doc_id = str(uuid5(NAMESPACE_URL, f"{organization_id}:{final_url}"))
        indexed = await local_storage.upload_and_index(
            file_name=file_name,
            data=payload_bytes,
            uploaded_content_type="text/markdown; charset=utf-8",
            organization_id=str(organization_id),
            document_id=doc_id,
        )
        return {"indexed": True, **indexed}

    async def crawl_and_ingest(self, request: Any) -> dict[str, Any]:
        """Development URL ingestion workflow: Crawl -> Embed -> Store in Vector DB(s)."""
        url = (getattr(request, "url", None) or "").strip()
        website_id = getattr(request, "website_id", None)
        organization_id = getattr(request, "organization_id", None)
        force_refresh = bool(getattr(request, "force_refresh", False))
        index_products = bool(getattr(request, "index_products", True))
        index_policy = bool(getattr(request, "index_policy", True))
        prune_missing = bool(getattr(request, "prune_missing", False))
        options = getattr(request, "options", None)
        opts_dict = (
            options.model_dump(exclude_none=True)
            if hasattr(options, "model_dump")
            else dict(options or {})
        )

        tenant_scope = website_id or (str(organization_id) if organization_id else None)
        crawl_result = await self.crawl_service.crawl(
            url,
            options=opts_dict,
            force_refresh=force_refresh,
            tenant_scope=tenant_scope,
        )

        products_indexed: dict[str, Any] | None = None
        if index_products and crawl_result.get("success") and self.recommendation_service is not None:
            if self.recommendation_service.is_ready:
                products_indexed = await self.recommendation_service.ingest(
                    crawl_result.get("data"),
                    website_id=website_id,
                    source_url=crawl_result.get("final_url") or crawl_result.get("url"),
                    prune_missing=prune_missing,
                )
            else:
                products_indexed = {
                    "indexed": False,
                    "reason": "RecommendationService is not ready.",
                }

        policy_indexed: dict[str, Any] | None = None
        if index_policy and crawl_result.get("success"):
            try:
                policy_indexed = await self._index_crawled_policy_local(
                    crawl_result=crawl_result,
                    organization_id=str(organization_id) if organization_id else None,
                )
            except Exception as exc:
                log.warning("Policy vector indexing skipped/failed for %s: %s", url, exc)
                policy_indexed = {"indexed": False, "reason": str(exc)}

        return {
            "success": bool(crawl_result.get("success")),
            "url": crawl_result.get("url") or url,
            "website_id": (products_indexed or {}).get("website_id") or website_id,
            "crawl": crawl_result,
            "products_indexed": products_indexed,
            "policy_indexed": policy_indexed,
        }

    async def process(self, request: Any, *, tenant_id: str | None = None) -> dict[str, Any]:
        """Validate request, classify intent first, optionally crawl if requested, and route."""
        message = (getattr(request, "message", None) or "").strip()
        if not message:
            raise ValidationServiceError("Message cannot be empty.")

        website_id = getattr(request, "website_id", None)
        website_url = getattr(request, "website_url", None)
        organization_id = getattr(request, "organization_id", None)
        session_id = getattr(request, "session_id", None)
        raw_context = getattr(request, "context", None)
        context = dict(raw_context) if isinstance(raw_context, dict) else {}
        if tenant_id:
            context["_tenant_id"] = tenant_id
        explicit_crawl = bool(getattr(request, "crawl", False))
        crawl_options = getattr(request, "crawl_options", None)

        # 1. Always classify intent first (tenant-scoped caching via website_id or organization_id)
        tenant_scope = website_id or (str(organization_id) if organization_id else None)
        intent_result = await self.intent_service.classify(
            message,
            context=context,
            tenant_id=tenant_scope,
        )

        # 2. Only invoke web crawling when explicitly requested (never on ordinary chat messages)
        crawl_result: dict[str, Any] | None = None
        if explicit_crawl:
            if not website_url:
                raise ValidationServiceError(
                    "website_url is required when crawl=true is explicitly requested."
                )
            opts_dict = (
                crawl_options.model_dump(exclude_none=True)
                if hasattr(crawl_options, "model_dump")
                else dict(crawl_options or {})
            )
            crawl_result = await self.crawl_service.crawl(
                website_url,
                options=opts_dict,
                tenant_scope=tenant_scope,
            )
            # If recommendation service is ready, index extracted entities from explicit crawl
            if (
                crawl_result.get("success")
                and self.recommendation_service is not None
                and self.recommendation_service.is_ready
            ):
                await self.recommendation_service.ingest(
                    crawl_result.get("data"),
                    website_id=website_id,
                    source_url=crawl_result.get("final_url") or crawl_result.get("url"),
                )
            # In local dev mode with organization_id, also index crawled policy prose into local pgvector
            if crawl_result.get("success") and organization_id and config.LOCAL_STORAGE_ENABLED:
                try:
                    await self._index_crawled_policy_local(
                        crawl_result=crawl_result,
                        organization_id=str(organization_id),
                    )
                except Exception as exc:
                    log.warning("Local policy indexing skipped during ai/process crawl: %s", exc)

        canonical_intent = intent_result.get("canonical_intent")
        if not canonical_intent:
            return {
                "status": "clarification_needed",
                "intent": intent_result,
                "pipeline": {
                    "pipeline": "none",
                    "status": "clarification_needed",
                    "implemented": True,
                    "message": intent_result.get("message"),
                    "data": None,
                },
                "crawl": crawl_result,
                "website_id": website_id,
            }

        # 3. Route to matching pipeline handler:
        #    - policy -> PolicyRAGPipelineHandler
        #    - recommendation -> RecommendationPipelineHandler
        #    - agentic -> UnsupportedPipelineHandler (not_implemented)
        handler = self.handlers.get(canonical_intent)
        if handler is None:
            pipeline_result = {
                "pipeline": f"{canonical_intent}_pipeline",
                "status": "not_implemented",
                "implemented": False,
                "message": f"No pipeline handler is registered for intent '{canonical_intent}'.",
                "data": None,
            }
        else:
            pipeline_result = await handler.execute(
                message=message,
                intent_result=intent_result,
                organization_id=str(organization_id) if organization_id else None,
                website_id=website_id,
                session_id=session_id,
                context=context,
            )

        return {
            "status": pipeline_result["status"],
            "intent": intent_result,
            "pipeline": pipeline_result,
            "crawl": crawl_result,
            "website_id": website_id,
        }
