"""HTTP routes for intent classification (/api/v1/intent)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.dependencies import get_intent_service
from app.schemas.intent import IntentClassifyRequest, IntentClassifyResponse
from app.services.intent_service import IntentService

router = APIRouter(prefix="/intent", tags=["intent"])


@router.post("/classify", response_model=IntentClassifyResponse)
async def classify_intent(
    body: IntentClassifyRequest,
    intent_service: IntentService = Depends(get_intent_service),
) -> IntentClassifyResponse:
    result = await intent_service.classify(
        text=body.text,
        context=body.context,
        tenant_id=body.tenant_id,
        bypass_cache=body.bypass_cache,
    )
    return IntentClassifyResponse(**result)
