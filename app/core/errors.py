"""
errors.py: centralized domain error hierarchy raised by services.

Services don't know about HTTP. They raise ServiceError(status, message, code=..., details=...);
main.py turns it into a consistent JSON response without leaking stack traces or secrets.
"""

from __future__ import annotations

from typing import Any


class ServiceError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code or f"http_{status}"
        self.details = details


class ValidationServiceError(ServiceError):
    def __init__(self, message: str, *, code: str = "validation_error", details: dict[str, Any] | None = None):
        super().__init__(422, message, code=code, details=details)


class BlockedURLServiceError(ServiceError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(403, message, code="blocked_url", details=details)


class ModelUnavailableError(ServiceError):
    def __init__(self, message: str, *, code: str = "model_unavailable", details: dict[str, Any] | None = None):
        super().__init__(503, message, code=code, details=details)


class InferenceServiceError(ServiceError):
    def __init__(self, message: str, *, code: str = "inference_error", details: dict[str, Any] | None = None):
        super().__init__(500, message, code=code, details=details)


class CrawlTimeoutServiceError(ServiceError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(504, message, code="crawl_timeout", details=details)


class CrawlUpstreamServiceError(ServiceError):
    def __init__(
        self,
        message: str,
        *,
        status: int = 502,
        code: str = "crawl_upstream_error",
        details: dict[str, Any] | None = None,
    ):
        super().__init__(status, message, code=code, details=details)


class UnsupportedPipelineError(ServiceError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(501, message, code="unsupported_pipeline", details=details)
