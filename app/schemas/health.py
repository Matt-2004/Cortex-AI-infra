"""Pydantic response schemas for liveness and readiness endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class LivenessResponse(BaseModel):
    status: str = "alive"


class ComponentHealth(BaseModel):
    status: str
    required: bool = True
    details: dict[str, Any] = Field(default_factory=dict)


class ReadinessResponse(BaseModel):
    status: str
    ready: bool
    components: dict[str, ComponentHealth]
