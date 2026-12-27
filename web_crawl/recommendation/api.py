"""FastAPI router and standalone application exposing the recommendation & intent-routing API."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from web_crawl.recommendation.config import RecommendationConfig
from web_crawl.recommendation.intent_integration import IntentDispatcher
from web_crawl.recommendation.pipeline import RecommendationPipeline
from web_crawl.recommendation.schemas.query import IntentType
from web_crawl.recommendation.schemas.response import FeedbackEvent, IngestionResult, RecommendationResponse


class IngestRequest(BaseModel):
    website_id: str | None = None
    source_url: str | None = None
    prune_missing: bool = False
    data: Any = Field(..., description="Processed Crawl4AI JSON or arbitrary nested website JSON.")


class ReindexRequest(BaseModel):
    website_id: str | None = None


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    website_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=25)
    retrieval_mode: str = Field(
        default="hybrid_rerank",
        pattern="^(sparse_only|dense_only|hybrid_rrf|hybrid_rerank)$",
    )


class ChatRouteRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    website_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=25)
    intent_override: IntentType | None = None
    context: dict[str, Any] = Field(default_factory=dict)


def create_recommendation_router(
    pipeline: RecommendationPipeline,
    dispatcher: IntentDispatcher | None = None,
) -> APIRouter:
    """Create a FastAPI APIRouter mountable in an existing FastAPI backend."""
    router = APIRouter(prefix="/recommendations", tags=["recommendations"])
    intent_dispatcher = dispatcher or IntentDispatcher(pipeline)

    @router.post("/ingest", response_model=IngestionResult)
    def ingest_entities(req: IngestRequest) -> IngestionResult:
        return pipeline.ingest(
            req.data,
            website_id=req.website_id,
            source_url=req.source_url,
            prune_missing=req.prune_missing,
        )

    @router.post("/index/reindex")
    def reindex_entities(req: ReindexRequest) -> dict[str, int]:
        return pipeline.reindex(website_id=req.website_id)

    @router.post("/query", response_model=RecommendationResponse)
    async def recommend(req: RecommendRequest) -> RecommendationResponse:
        return await pipeline.recommend(
            req.query,
            website_id=req.website_id,
            top_k=req.top_k,
            retrieval_mode=req.retrieval_mode,
        )

    @router.post("/feedback", response_model=FeedbackEvent)
    def submit_feedback(event: FeedbackEvent) -> FeedbackEvent:
        return pipeline.record_feedback(event)

    @router.get("/feedback/summary")
    def feedback_summary(website_id: str | None = Query(default=None)) -> dict[str, Any]:
        return pipeline.feedback.summary(website_id=website_id)

    @router.get("/entities")
    def list_entities(
        website_id: str | None = Query(default=None),
        entity_type: str | None = Query(default=None),
    ) -> dict[str, Any]:
        entities = pipeline.repository.list_entities(website_id=website_id, entity_type=entity_type)
        return {
            "count": len(entities),
            "entities": [e.model_dump(mode="json") for e in entities],
        }

    @router.delete("/entities/{entity_id}")
    def delete_entity(
        entity_id: str,
        website_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        deleted = pipeline.repository.delete_entity(entity_id, website_id=website_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Entity not found")
        return {"deleted": True, "entity_id": entity_id}

    @router.get("/schemas")
    def list_schemas() -> dict[str, Any]:
        return {
            "entity_types": pipeline.registry.list_entity_types(),
            "schemas": {
                et: pipeline.registry.get_schema(et).model_dump(mode="json")
                for et in pipeline.registry.list_entity_types()
                if pipeline.registry.get_schema(et) is not None
            },
        }

    @router.post("/evaluate")
    async def evaluate_pipeline() -> dict[str, Any]:
        from pathlib import Path
        from web_crawl.recommendation.evaluation.benchmark import run_benchmark

        fitlab_path = Path("tests/fixtures/fitlab_courses_processed.json")
        return await run_benchmark(
            config=pipeline.config,
            fitlab_json_path=fitlab_path if fitlab_path.exists() else None,
        )

    @router.post("/route")
    async def route_intent(req: ChatRouteRequest) -> dict[str, Any]:
        res = await intent_dispatcher.route(
            req.query,
            intent_override=req.intent_override,
            website_id=req.website_id,
            top_k=req.top_k,
            context=req.context,
        )
        return {
            "intent": res.intent.value,
            "pipeline_used": res.pipeline_used,
            "payload": res.payload,
        }

    return router


def create_app(
    config: RecommendationConfig | None = None,
    *,
    pipeline: RecommendationPipeline | None = None,
    dispatcher: IntentDispatcher | None = None,
) -> FastAPI:
    """Create a standalone FastAPI service for the recommendation system."""
    app = FastAPI(
        title="Universal Multi-Domain Recommendation API",
        version="1.0.0",
    )
    active_pipeline = pipeline or RecommendationPipeline(config=config)
    app.include_router(create_recommendation_router(active_pipeline, dispatcher=dispatcher))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "embedding_model": active_pipeline.embedding_service.model_name,
            "embedding_version": active_pipeline.embedding_service.model_version,
            "reranker_model": active_pipeline.reranker.model_label or "disabled",
        }

    return app
