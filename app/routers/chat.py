"""
chat.py: HTTP route for answers (retrieval pipeline). Only HTTP here; the work is in services/chat/answer.py.

  POST /policy/stream   PolicyQuestion {"organization_id" | "organizationId", "question",
                                        "session_id" | "sessionId"?, "top_k"?, "history"?}
                        -> text/event-stream: sources -> token... -> done  (or error)
"""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.dependencies import get_website_ingestion_service, resolve_organization
from app.services.website_ingestion_service import WebsiteIngestionService
from app.schemas.chat import PolicyQuestion
from app.services.chat.answer import answer_stream

router = APIRouter(tags=["answers"])


@router.post("/policy/stream")
async def policy_stream(
    body: PolicyQuestion, request: Request,
    websites: WebsiteIngestionService = Depends(get_website_ingestion_service),
):
    organization = resolve_organization(request, str(body.organization_id))
    return StreamingResponse(
        answer_stream(
            organization,
            body.question.strip(),
            body.top_k,
            body.history,
            session_id=body.session_id,
            websites=websites,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
