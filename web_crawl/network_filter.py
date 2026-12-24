"""Network request/response separation, classification, filtering, and PII/secret scrubbing."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from .config import NetworkFilterSettings

STATIC_EXTENSIONS = (
    ".js",
    ".mjs",
    ".cjs",
    ".css",
    ".map",
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
    ".eot",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".avif",
    ".svg",
    ".ico",
    ".bmp",
    ".mp4",
    ".webm",
    ".mp3",
    ".wav",
    ".ogg",
    ".wasm",
    ".pdf",
    ".zip",
)

IGNORED_RESOURCE_TYPES = {
    "stylesheet",
    "font",
    "image",
    "media",
    "script",
    "manifest",
    "websocket",
    "eventsource",
    "ping",
    "cspviolationreport",
    "other",
}

IGNORED_CONTENT_TYPE_PREFIXES = (
    "text/css",
    "text/javascript",
    "application/javascript",
    "application/x-javascript",
    "application/ecmascript",
    "font/",
    "image/",
    "audio/",
    "video/",
    "application/font",
    "application/vnd.ms-fontobject",
    "application/octet-stream",
    "application/wasm",
)

TRACKING_DOMAINS = (
    "google-analytics.com",
    "googletagmanager.com",
    "analytics.google.com",
    "doubleclick.net",
    "googlesyndication.com",
    "googleadservices.com",
    "facebook.net",
    "connect.facebook.net",
    "facebook.com/tr",
    "segment.io",
    "segment.com",
    "mixpanel.com",
    "hotjar.com",
    "hotjar.io",
    "sentry.io",
    "ingest.sentry.io",
    "posthog.com",
    "clarity.ms",
    "plausible.io",
    "amplitude.com",
    "intercom.io",
    "fullstory.com",
    "newrelic.com",
    "nr-data.net",
    "datadoghq.com",
    "bugsnag.com",
    "logrocket.io",
    "heap.io",
    "heapanalytics.com",
    "hubspot.com",
    "hs-analytics.net",
    "tiktok.com",
    "snapchat.com",
    "ads-twitter.com",
    "vercel-insights.com",
    "va.vercel-scripts.com",
)

TRACKING_PATH_SUBSTRINGS = (
    "/_vercel/insights",
    "/_vercel/speed-insights",
    "/_next/static/",
    "/gtag/",
    "/analytics",
    "/telemetry",
    "/beacon",
    "/collect",
    "/pixel",
    "/widget.js",
    "/favicon.ico",
)

SENSITIVE_HEADER_NAMES = {
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "x-auth-token",
    "x-access-token",
    "x-refresh-token",
    "x-csrf-token",
    "x-xsrf-token",
    "x-session-id",
    "api-key",
    "apikey",
}

SENSITIVE_FIELD_PATTERNS = re.compile(
    r"(?:^|[_\-\s])("
    r"password|passwd|pwd|secret|token|access_token|refresh_token|id_token|"
    r"api_key|apikey|private_key|client_secret|authorization|cookie|set_cookie|"
    r"session_id|sessionid|jwt|bearer|ssn|social_security|credit_card|"
    r"card_number|cvv|cvc|otp|pin_code|salt|hash"
    r")(?:$|[_\-\s])",
    re.IGNORECASE,
)

_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}\b", re.IGNORECASE)
_RSC_LINE_RE = re.compile(r"^[0-9a-fA-F]+:(?:I\[|HL\[|E\{|T[0-9a-fA-F]+,|\[|\{|\"|null)", re.MULTILINE)
_AUTH_ENDPOINT_RE = re.compile(r"/api/(?:auth|login|logout|session|token|csrf)\b", re.IGNORECASE)


@dataclass(slots=True)
class FilteredResponse:
    url: str
    status: int
    method: str
    resource_type: str
    content_type: str
    detected_format: str
    body_text: str
    truncated: bool = False
    priority_score: float = 0.0
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class NetworkSummary:
    total_events: int = 0
    request_count: int = 0
    response_count: int = 0
    failed_requests: list[dict[str, Any]] = field(default_factory=list)
    capture_errors: int = 0
    filtered_responses: list[FilteredResponse] = field(default_factory=list)
    auth_endpoint_statuses: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def redact_sensitive_text(text: str) -> str:
    """Scrub Bearer tokens and JWTs from free-form strings."""
    if not text:
        return text
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", text)
    cleaned = _JWT_RE.sub("[REDACTED_JWT]", cleaned)
    return cleaned


def scrub_sensitive_data(value: Any) -> Any:
    """Recursively remove or redact sensitive keys, tokens, cookies, and credentials."""
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, list):
        return [scrub_sensitive_data(item) for item in value]
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, val in value.items():
            key_str = str(key)
            if key_str.lower() in SENSITIVE_HEADER_NAMES or SENSITIVE_FIELD_PATTERNS.search(key_str):
                continue
            cleaned[key_str] = scrub_sensitive_data(val)
        return cleaned
    return value


def sanitize_headers(headers: dict[str, Any] | None) -> dict[str, str]:
    """Keep only safe, non-sensitive response headers."""
    if not isinstance(headers, dict):
        return {}
    safe_keys = {"content-type", "content-length", "cache-control", "x-powered-by", "vary"}
    result: dict[str, str] = {}
    for k, v in headers.items():
        kl = str(k).lower()
        if kl in SENSITIVE_HEADER_NAMES:
            continue
        if kl in safe_keys:
            result[kl] = str(v)
    return result


def extract_body_text(body: Any, max_chars: int) -> tuple[str, bool]:
    """Safely extract UTF-8 text from Crawl4AI response body variants."""
    if body is None:
        return "", False

    text = ""
    if isinstance(body, str):
        text = body
    elif isinstance(body, bytes):
        text = body.decode("utf-8", errors="replace")
    elif isinstance(body, dict):
        if isinstance(body.get("text"), str):
            text = body["text"]
        elif isinstance(body.get("base64"), str):
            try:
                decoded = base64.b64decode(body["base64"], validate=False)
                text = decoded.decode("utf-8", errors="replace")
            except Exception:
                return "", False
        elif isinstance(body.get("body"), str):
            text = body["body"]
        else:
            return "", False
    else:
        return "", False

    # Reject binary-looking payloads with many NUL bytes
    if "\x00" in text[:512]:
        return "", False

    if len(text) > max_chars:
        return text[:max_chars], True
    return text, False


def is_tracking_or_static_url(url: str) -> bool:
    """Return True if URL is a static asset, analytics/tracking endpoint, or framework bundle."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path.lower()
    full_no_scheme = f"{host}{path}"

    if any(domain in host or domain in full_no_scheme for domain in TRACKING_DOMAINS):
        return True
    if any(substr in path for substr in TRACKING_PATH_SUBSTRINGS):
        return True
    if any(path.endswith(ext) for ext in STATIC_EXTENSIONS):
        return True
    return False


def detect_response_format(content_type: str, body_text: str, url: str = "") -> str:
    """Identify response payload format using Content-Type headers and body sniffing."""
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    sample = body_text.lstrip()[:512]
    sample_lower = sample.lower()

    if any(ct.startswith(prefix) for prefix in IGNORED_CONTENT_TYPE_PREFIXES):
        return "asset"

    if ct == "text/x-component":
        return "rsc"
    if ct == "application/json" or ct.endswith("+json") or ct == "text/json":
        return "json"
    if ct in ("application/xml", "text/xml", "application/rss+xml", "application/atom+xml") or ct.endswith("+xml"):
        return "xml"
    if ct in ("text/html", "application/xhtml+xml"):
        return "html"

    # Body inspection fallback (handles missing or generic content-types)
    if not sample:
        return "empty"
    if ("_rsc=" in url or ct == "text/plain" or not ct) and _RSC_LINE_RE.search(sample):
        return "rsc"
    if sample.startswith((")]}',", ")]}'\n")):
        return "json"
    if sample[0] in "{[":
        return "json"
    if sample_lower.startswith(("<!doctype html", "<html", "<head", "<body")):
        return "html"
    if sample_lower.startswith(("<?xml", "<rss", "<feed", "<urlset", "<sitemapindex")):
        return "xml"
    if ct == "text/plain":
        return "text"
    return "unknown"


def _compute_priority_score(
    *,
    url: str,
    status: int,
    resource_type: str,
    detected_format: str,
    body_len: int,
) -> float:
    score = 0.0
    if 200 <= status < 300:
        score += 40.0
    else:
        score -= 30.0

    if resource_type in ("fetch", "xhr"):
        score += 35.0
    elif resource_type == "document":
        score += 5.0

    format_weights = {
        "json": 40.0,
        "rsc": 20.0,
        "xml": 15.0,
        "text": 8.0,
        "html": 5.0,
    }
    score += format_weights.get(detected_format, 0.0)

    url_lower = url.lower()
    if any(seg in url_lower for seg in ("/api/", "/graphql", "/v1/", "/v2/", "/rest/", "/catalog", "/courses", "/products", "/items", "/services", "/posts", "/articles")):
        score += 20.0
    if _AUTH_ENDPOINT_RE.search(url_lower):
        score -= 25.0
    if body_len >= 100:
        score += 10.0
    if body_len >= 1000:
        score += 5.0
    return score


def process_network_events(
    network_events: list[dict[str, Any]] | None,
    *,
    settings: NetworkFilterSettings | None = None,
    page_url: str = "",
) -> NetworkSummary:
    """Separate, correlate, classify, filter, and sanitize captured network events."""
    cfg = settings or NetworkFilterSettings()
    summary = NetworkSummary()
    if not network_events:
        return summary

    summary.total_events = len(network_events)

    # First pass: index request metadata by URL so responses inherit resource_type & method
    request_meta: dict[str, list[dict[str, str]]] = {}
    raw_responses: list[dict[str, Any]] = []

    for event in network_events:
        if not isinstance(event, dict):
            continue
        event_type = event.get("event_type")
        if event_type == "request":
            summary.request_count += 1
            url = str(event.get("url") or "")
            if url:
                request_meta.setdefault(url, []).append(
                    {
                        "method": str(event.get("method") or "GET").upper(),
                        "resource_type": str(event.get("resource_type") or "other").lower(),
                    }
                )
        elif event_type == "response":
            summary.response_count += 1
            raw_responses.append(event)
        elif event_type == "request_failed":
            req_url = str(event.get("url") or "")
            if not is_tracking_or_static_url(req_url):
                summary.failed_requests.append(
                    {
                        "url": req_url,
                        "method": str(event.get("method") or "GET").upper(),
                        "resource_type": str(event.get("resource_type") or "other").lower(),
                        "failure_text": str(event.get("failure_text") or "Unknown failure"),
                    }
                )
        elif event_type and "error" in str(event_type):
            summary.capture_errors += 1

    # Second pass: classify and filter responses
    seen_response_keys: set[tuple[str, int, int]] = set()
    candidates: list[FilteredResponse] = []

    for resp in raw_responses:
        url = str(resp.get("url") or "")
        if not url or is_tracking_or_static_url(url):
            continue

        status = resp.get("status")
        if not isinstance(status, int):
            continue

        meta_queue = request_meta.get(url)
        req_info = meta_queue.pop(0) if meta_queue else {"method": "GET", "resource_type": "unknown"}
        resource_type = req_info["resource_type"]
        method = req_info["method"]

        headers = resp.get("headers") if isinstance(resp.get("headers"), dict) else {}
        content_type = ""
        for k, v in headers.items():
            if str(k).lower() == "content-type":
                content_type = str(v)
                break

        # Track auth endpoints separately (useful diagnostics without leaking secrets)
        if _AUTH_ENDPOINT_RE.search(url):
            summary.auth_endpoint_statuses.append({"url": url, "status": status, "method": method})
            if status in (401, 403):
                continue

        # Skip non-business resource types unless content-type explicitly indicates JSON/RSC/XML
        ct_base = content_type.split(";", 1)[0].strip().lower()
        if resource_type in IGNORED_RESOURCE_TYPES and ct_base not in (
            "application/json",
            "text/x-component",
            "application/xml",
            "text/xml",
        ):
            continue

        # Only keep successful responses (2xx) for business data extraction
        if not (200 <= status < 300):
            continue

        body_text, truncated = extract_body_text(resp.get("body"), cfg.max_body_chars)
        detected_format = detect_response_format(content_type, body_text, url=url)

        if detected_format in ("asset", "empty", "unknown"):
            continue

        # Skip duplicating the primary page HTML document (handled by html_parser directly)
        if detected_format == "html" and page_url and url.rstrip("/") == page_url.rstrip("/"):
            continue

        dedup_key = (url, status, len(body_text))
        if dedup_key in seen_response_keys:
            continue
        seen_response_keys.add(dedup_key)

        priority = _compute_priority_score(
            url=url,
            status=status,
            resource_type=resource_type,
            detected_format=detected_format,
            body_len=len(body_text),
        )

        candidates.append(
            FilteredResponse(
                url=url,
                status=status,
                method=method,
                resource_type=resource_type,
                content_type=ct_base or detected_format,
                detected_format=detected_format,
                body_text=body_text,
                truncated=truncated,
                priority_score=priority,
                headers=sanitize_headers(headers),
            )
        )

    candidates.sort(key=lambda r: r.priority_score, reverse=True)
    summary.filtered_responses = candidates[: cfg.max_useful_responses]
    if summary.capture_errors:
        summary.warnings.append(
            f"Encountered {summary.capture_errors} network capture error(s) (likely binary/unreadable response bodies)."
        )
    return summary
