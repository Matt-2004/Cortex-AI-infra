"""HTTP routes for unified AI orchestration (/api/v1/ai)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.dependencies import get_ai_service, get_tenant_id
from app.schemas.ai import AIProcessRequest, AIProcessResponse
from app.services.ai_service import AIService

router = APIRouter(prefix="/ai", tags=["ai"])


@router.post("/process", response_model=AIProcessResponse)
async def process_ai_request(
    body: AIProcessRequest,
    tenant_id: str = Depends(get_tenant_id),
    ai_service: AIService = Depends(get_ai_service),
) -> AIProcessResponse:
    result = await ai_service.process(body, tenant_id=tenant_id)
    return AIProcessResponse(**result)
