"""HTTP routes for product/entity recommendation ingestion and retrieval (/api/v1/recommendations)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from app.dependencies import get_recommendation_service
from app.schemas.recommendation import (
    RecommendationIngestRequest,
    RecommendationQueryRequest,
    RecommendationQueryResponse,
)
from app.services.recommendation_service import RecommendationService

router = APIRouter(prefix="/recommendations", tags=["recommendations"])


@router.post("/ingest")
async def ingest_recommendations(
    body: RecommendationIngestRequest,
    rec_service: RecommendationService = Depends(get_recommendation_service),
) -> dict[str, Any]:
    return await rec_service.ingest(
        body.data,
        website_id=body.website_id,
        source_url=body.source_url,
        prune_missing=body.prune_missing,
    )


@router.post("/query", response_model=RecommendationQueryResponse)
async def query_recommendations(
    body: RecommendationQueryRequest,
    rec_service: RecommendationService = Depends(get_recommendation_service),
) -> RecommendationQueryResponse:
    result = await rec_service.recommend(
        body.query,
        website_id=body.website_id,
        top_k=body.top_k,
        retrieval_mode=body.retrieval_mode,
        bypass_cache=body.bypass_cache,
    )
    return RecommendationQueryResponse(**result)


@router.get("/entities")
async def list_recommendation_entities(
    website_id: str | None = Query(default=None),
    entity_type: str | None = Query(default=None),
    rec_service: RecommendationService = Depends(get_recommendation_service),
) -> dict[str, Any]:
    entities = rec_service.list_entities(website_id=website_id, entity_type=entity_type)
    return {"count": len(entities), "entities": entities}


@router.delete("/entities/{entity_id}")
async def delete_recommendation_entity(
    entity_id: str,
    website_id: str | None = Query(default=None),
    rec_service: RecommendationService = Depends(get_recommendation_service),
) -> dict[str, Any]:
    deleted = await rec_service.delete_entity(entity_id, website_id=website_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Entity not found.")
    return {"deleted": True, "entity_id": entity_id}
