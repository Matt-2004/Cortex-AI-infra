"""Independent HTTP status, error-page, authentication, and empty-page validation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from urllib.parse import urlparse


class CrawlStatus(StrEnum):
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    HTTP_ERROR = "http_error"
    AUTH_REQUIRED = "auth_required"
    SOFT_404 = "soft_404"
    EMPTY_PAGE = "empty_page"
    NETWORK_ERROR = "network_error"
    BLOCKED_BY_ROBOTS = "blocked_by_robots"
    VALIDATION_ERROR = "validation_error"


@dataclass(slots=True)
class ResponseValidationResult:
    crawl_status: CrawlStatus
    http_status: int | None
    is_valid: bool
    is_retryable: bool = False
    auth_detected: bool = False
    error_page_detected: bool = False
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


_SOFT_404_TITLE_PATTERNS = [
    re.compile(r"\b404\b", re.IGNORECASE),
    re.compile(r"page\s+not\s+found", re.IGNORECASE),
    re.compile(r"could\s+not\s+be\s+found", re.IGNORECASE),
    re.compile(r"doesn['’]?t\s+exist", re.IGNORECASE),
    re.compile(r"\bnot\s+found\b", re.IGNORECASE),
]

_SERVER_ERROR_TITLE_PATTERNS = [
    re.compile(r"\b50[0234]\b", re.IGNORECASE),
    re.compile(r"internal\s+server\s+error", re.IGNORECASE),
    re.compile(r"service\s+unavailable", re.IGNORECASE),
    re.compile(r"application\s+error", re.IGNORECASE),
    re.compile(r"something\s+went\s+wrong", re.IGNORECASE),
]

_SOFT_404_BODY_PATTERNS = [
    re.compile(r"404\s*[:\-|]\s*this\s+page\s+could\s+not\s+be\s+found", re.IGNORECASE),
    re.compile(r"this\s+page\s+could\s+not\s+be\s+found", re.IGNORECASE),
    re.compile(r"the\s+page\s+you\s+(?:are\s+looking\s+for|requested)\s+(?:was\s+not|could\s+not\s+be)\s+found", re.IGNORECASE),
    re.compile(r"error\s+404\b", re.IGNORECASE),
]

_AUTH_PATH_SEGMENTS = ("/login", "/signin", "/sign-in", "/auth", "/sso", "/oauth", "/account/login")

_AUTH_BODY_PATTERNS = [
    re.compile(r"please\s+(?:log\s*in|sign\s*in)\s+to\s+continue", re.IGNORECASE),
    re.compile(r"you\s+must\s+be\s+logged\s+in", re.IGNORECASE),
    re.compile(r"authentication\s+required", re.IGNORECASE),
    re.compile(r"access\s+denied", re.IGNORECASE),
]

RETRYABLE_HTTP_STATUSES = {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 524}


def _effective_http_status(
    status_code: int | None,
    redirected_status_code: int | None,
) -> int | None:
    """Resolve the most specific HTTP status code returned for the final document."""
    if isinstance(redirected_status_code, int) and redirected_status_code > 0:
        # Prefer final status when redirected (e.g., 302 -> 200 or 302 -> 404)
        if status_code is None or status_code in (301, 302, 303, 307, 308):
            return redirected_status_code
    if isinstance(status_code, int) and status_code > 0:
        return status_code
    if isinstance(redirected_status_code, int) and redirected_status_code > 0:
        return redirected_status_code
    return None


def _is_auth_redirect(source_url: str, final_url: str | None) -> bool:
    if not final_url:
        return False
    src_path = urlparse(source_url).path.lower()
    fin_path = urlparse(final_url).path.lower()
    if any(seg in src_path for seg in _AUTH_PATH_SEGMENTS):
        return False
    return any(seg in fin_path for seg in _AUTH_PATH_SEGMENTS)


def validate_response(
    *,
    source_url: str,
    final_url: str | None,
    status_code: int | None,
    redirected_status_code: int | None = None,
    crawl4ai_success: bool | None = None,
    error_message: str | None = None,
    title: str | None = None,
    main_text: str = "",
    has_useful_data: bool = False,
    failed_network_requests: list[dict[str, Any]] | None = None,
) -> ResponseValidationResult:
    """Validate crawl response independently of Crawl4AI's `success` boolean."""
    warnings: list[str] = []
    errors: list[str] = []
    http_status = _effective_http_status(status_code, redirected_status_code)

    if failed_network_requests:
        api_failures = [
            req for req in failed_network_requests
            if req.get("resource_type") in {"fetch", "xhr", "document"}
        ]
        if api_failures:
            warnings.append(
                f"{len(api_failures)} critical network request(s) failed during page load."
            )

    # 1. Transport / browser failure (no HTTP status or explicit Crawl4AI error)
    if http_status is None:
        msg = error_message or "No HTTP response status received from target server."
        errors.append(msg)
        return ResponseValidationResult(
            crawl_status=CrawlStatus.NETWORK_ERROR,
            http_status=None,
            is_valid=False,
            is_retryable=True,
            warnings=warnings,
            errors=errors,
        )

    # 2. Explicit authentication / authorization HTTP statuses
    if http_status in (401, 403):
        msg = f"HTTP {http_status}: Access denied or authentication required for {final_url or source_url}."
        errors.append(msg)
        if crawl4ai_success:
            warnings.append(
                f"Crawl4AI reported success=True despite HTTP {http_status}; overridden to auth_required."
            )
        return ResponseValidationResult(
            crawl_status=CrawlStatus.AUTH_REQUIRED,
            http_status=http_status,
            is_valid=False,
            is_retryable=False,
            auth_detected=True,
            warnings=warnings,
            errors=errors,
        )

    # 3. Other 4xx / 5xx HTTP errors (independent of Crawl4AI's success flag)
    if http_status >= 400:
        retryable = http_status in RETRYABLE_HTTP_STATUSES
        msg = f"HTTP {http_status} error returned for {final_url or source_url}."
        errors.append(msg)
        if crawl4ai_success:
            warnings.append(
                f"Crawl4AI reported success=True despite HTTP {http_status}; overridden to http_error."
            )
        return ResponseValidationResult(
            crawl_status=CrawlStatus.HTTP_ERROR,
            http_status=http_status,
            is_valid=False,
            is_retryable=retryable,
            error_page_detected=True,
            warnings=warnings,
            errors=errors,
        )

    if crawl4ai_success is False and error_message:
        errors.append(error_message)
        return ResponseValidationResult(
            crawl_status=CrawlStatus.NETWORK_ERROR,
            http_status=http_status,
            is_valid=False,
            is_retryable=True,
            warnings=warnings,
            errors=errors,
        )

    clean_title = (title or "").strip()
    clean_text = (main_text or "").strip()

    # 4. Redirect to login page or explicit auth wall on HTTP 200
    if _is_auth_redirect(source_url, final_url):
        msg = f"Redirected to authentication page ({final_url})."
        errors.append(msg)
        return ResponseValidationResult(
            crawl_status=CrawlStatus.AUTH_REQUIRED,
            http_status=http_status,
            is_valid=False,
            is_retryable=False,
            auth_detected=True,
            warnings=warnings,
            errors=errors,
        )

    if not has_useful_data and len(clean_text) < 400:
        if any(pat.search(clean_text) for pat in _AUTH_BODY_PATTERNS):
            errors.append("Page content indicates authentication is required to view this resource.")
            return ResponseValidationResult(
                crawl_status=CrawlStatus.AUTH_REQUIRED,
                http_status=http_status,
                is_valid=False,
                is_retryable=False,
                auth_detected=True,
                warnings=warnings,
                errors=errors,
            )

    # 5. Soft 404 / error page served with HTTP 200
    title_is_404 = any(pat.search(clean_title) for pat in _SOFT_404_TITLE_PATTERNS)
    body_is_404 = any(pat.search(clean_text) for pat in _SOFT_404_BODY_PATTERNS)
    title_is_5xx = any(pat.search(clean_title) for pat in _SERVER_ERROR_TITLE_PATTERNS)

    if not has_useful_data and (
        (title_is_404 and len(clean_text) < 600)
        or (body_is_404 and len(clean_text) < 400)
    ):
        errors.append(f"Detected soft-404 error page (HTTP {http_status}, title={clean_title!r}).")
        return ResponseValidationResult(
            crawl_status=CrawlStatus.SOFT_404,
            http_status=http_status,
            is_valid=False,
            is_retryable=False,
            error_page_detected=True,
            warnings=warnings,
            errors=errors,
        )

    if not has_useful_data and title_is_5xx and len(clean_text) < 500:
        errors.append(f"Detected error page content despite HTTP {http_status} (title={clean_title!r}).")
        return ResponseValidationResult(
            crawl_status=CrawlStatus.HTTP_ERROR,
            http_status=http_status,
            is_valid=False,
            is_retryable=True,
            error_page_detected=True,
            warnings=warnings,
            errors=errors,
        )

    # 6. Empty page check
    if len(clean_text) < 25 and not has_useful_data:
        errors.append("Page rendered empty or near-empty content with no structured/API data.")
        return ResponseValidationResult(
            crawl_status=CrawlStatus.EMPTY_PAGE,
            http_status=http_status,
            is_valid=False,
            is_retryable=True,
            warnings=warnings,
            errors=errors,
        )

    status = CrawlStatus.PARTIAL_SUCCESS if warnings else CrawlStatus.SUCCESS
    return ResponseValidationResult(
        crawl_status=status,
        http_status=http_status,
        is_valid=True,
        is_retryable=False,
        warnings=warnings,
        errors=errors,
    )
