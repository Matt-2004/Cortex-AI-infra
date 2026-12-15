"""
chat.py: HTTP route for answers (retrieval pipeline). Only HTTP here; the work is in services/chat/answer.py.

  POST /policy/stream   PolicyQuestion {"organization_id" | "organizationId", "question",
                                        "session_id" | "sessionId"?, "top_k"?, "history"?}
                        -> text/event-stream: sources -> token... -> done  (or error)
"""

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.schemas.chat import PolicyQuestion
from app.services.chat.answer import answer_stream

router = APIRouter(tags=["answers"])


@router.post("/policy/stream")
async def policy_stream(body: PolicyQuestion):
    return StreamingResponse(
        answer_stream(
            str(body.organization_id),
            body.question.strip(),
            body.top_k,
            body.history,
            session_id=body.session_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
