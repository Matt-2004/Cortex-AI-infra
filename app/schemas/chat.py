"""
chat.py: request bodies for POST /policy/stream. FastAPI validates them; a bad body is a 422 JSON response.
"""

from typing import Literal
from uuid import UUID

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class PolicyQuestion(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    # accepts both "organization_id" and "organizationId"
    organization_id: UUID = Field(alias="organizationId")
    session_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("session_id", "sessionId", "conversation_id", "conversationId"),
        max_length=128,
    )
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=6, ge=1, le=10)
    history: list[ChatTurn] = Field(
        default_factory=list, max_length=20
    )  # earlier turns, oldest first
