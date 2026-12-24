"""URL parsing, normalization, validation, and SSRF protection."""

from __future__ import annotations

import ipaddress
import re
import shlex
import socket
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

ALLOWED_SCHEMES = {"http", "https"}

BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
}

BLOCKED_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".home.arpa",
    ".localdomain",
)

TRACKING_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "fbclid",
    "gclid",
    "dclid",
    "msclkid",
    "mc_cid",
    "mc_eid",
    "_rsc",
    "ref",
    "ref_src",
}

_HOSTNAME_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$", re.IGNORECASE)
_CONTROL_OR_SPACE_RE = re.compile(r"[\s\x00-\x1f\x7f]")


class URLValidationError(ValueError):
    """Raised when a user-provided URL is invalid or unsafe."""


def split_url_and_stray_flags(raw_input: str) -> tuple[str, list[str]]:
    """Separate a URL from accidental CLI flags or trailing tokens in interactive input.

    Returns:
        (candidate_url, stray_tokens)
    """
    cleaned = raw_input.strip()
    if not cleaned:
        raise URLValidationError("URL cannot be empty.")

    try:
        tokens = shlex.split(cleaned)
    except ValueError:
        tokens = cleaned.split()

    if not tokens:
        raise URLValidationError("URL cannot be empty.")

    url_tokens: list[str] = []
    stray_tokens: list[str] = []
    for token in tokens:
        if token.startswith("-"):
            stray_tokens.append(token)
        elif not url_tokens:
            url_tokens.append(token)
        else:
            stray_tokens.append(token)

    if not url_tokens:
        raise URLValidationError(
            f"Expected a website URL, but received CLI flags only: {' '.join(stray_tokens)}"
        )

    return url_tokens[0], stray_tokens


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _is_valid_hostname(hostname: str) -> bool:
    if not hostname or len(hostname) > 253:
        return False
    host = hostname.rstrip(".")
    # Allow IP literal (checked separately by SSRF validator)
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass

    labels = host.split(".")
    if len(labels) < 2 and host.lower() != "localhost":
        return False
    return all(_HOSTNAME_LABEL_RE.match(label) for label in labels)


def check_ssrf(
    hostname: str,
    *,
    allow_private_networks: bool = False,
    resolve_dns: bool = True,
) -> None:
    """Validate that a hostname does not point to private, loopback, or metadata networks."""
    if allow_private_networks:
        return

    host_lower = hostname.lower().rstrip(".")
    if host_lower in BLOCKED_HOSTNAMES or host_lower.endswith(BLOCKED_SUFFIXES):
        raise URLValidationError(f"Blocked potentially unsafe host (SSRF protection): {hostname!r}")

    # Direct IP address check
    try:
        ip_obj = ipaddress.ip_address(host_lower)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if _is_forbidden_ip(ip_obj):
            raise URLValidationError(
                f"Blocked non-public IP address (SSRF protection): {hostname!r}"
            )
        return

    if not resolve_dns:
        return

    try:
        addr_infos = socket.getaddrinfo(host_lower, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise URLValidationError(f"Could not resolve hostname {hostname!r}: {exc}") from exc

    resolved_ips: set[str] = set()
    for info in addr_infos:
        sockaddr = info[4]
        if sockaddr:
            resolved_ips.add(sockaddr[0])

    if not resolved_ips:
        raise URLValidationError(f"Hostname {hostname!r} resolved to no IP addresses.")

    for ip_str in resolved_ips:
        ip_parsed = ipaddress.ip_address(ip_str)
        if _is_forbidden_ip(ip_parsed):
            raise URLValidationError(
                f"Hostname {hostname!r} resolved to blocked non-public IP {ip_str} (SSRF protection)."
            )


def validate_url(
    raw_url: str,
    *,
    allow_private_networks: bool = False,
    resolve_dns: bool = True,
) -> str:
    """Validate, normalize, and SSRF-check a user-provided website URL."""
    if not isinstance(raw_url, str):
        raise URLValidationError("URL must be a string.")

    url = raw_url.strip()
    if not url:
        raise URLValidationError("URL cannot be empty.")

    if _CONTROL_OR_SPACE_RE.search(url):
        raise URLValidationError(
            f"URL contains whitespace or control characters (did you include CLI flags in the URL?): {raw_url!r}"
        )

    if url.startswith("-"):
        raise URLValidationError(
            f"Received CLI flag {raw_url!r} where a website URL was expected."
        )

    if "://" not in url:
        # Reject unknown explicit schemes like javascript:, file:, mailto:, data:
        # while allowing bare host:port inputs like example.com:443/path.
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+-]*:(?!\d+(?:/|\?|#|$))", url):
            scheme = url.split(":", 1)[0].lower()
            if scheme not in ALLOWED_SCHEMES:
                raise URLValidationError(f"Unsupported URL scheme: {scheme!r}")
        url = f"https://{url}"

    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise URLValidationError(f"Unsupported URL scheme {scheme!r}; only http and https are allowed.")

    if parsed.username or parsed.password:
        raise URLValidationError("URLs containing embedded credentials are not allowed.")

    hostname = parsed.hostname
    if not hostname or not _is_valid_hostname(hostname):
        raise URLValidationError(f"Invalid hostname in URL: {raw_url!r}")

    try:
        port = parsed.port
    except ValueError as exc:
        raise URLValidationError(f"Invalid port in URL {raw_url!r}: {exc}") from exc

    if port is not None and not (1 <= port <= 65535):
        raise URLValidationError(f"Port out of range in URL: {port}")

    # Detect suspicious stray flag segments accidentally appended to the path
    if re.search(r"(?:^|/|\s)--[a-z0-9-]+$", parsed.path, re.IGNORECASE):
        raise URLValidationError(
            f"URL path appears to contain a CLI flag ({parsed.path!r}). Pass CLI options separately."
        )

    check_ssrf(
        hostname,
        allow_private_networks=allow_private_networks,
        resolve_dns=resolve_dns,
    )

    netloc = hostname.lower()
    if ":" in netloc and not netloc.startswith("["):
        netloc = f"[{netloc}]"
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{netloc}:{port}"

    path = parsed.path or "/"
    normalized = urlunparse((scheme, netloc, path, "", parsed.query, ""))
    return normalized


def canonicalize_url(url: str, base_url: str | None = None) -> str | None:
    """Resolve relative URLs and produce a deduplication-friendly canonical URL."""
    if not url or not isinstance(url, str):
        return None
    raw = url.strip()
    if not raw or raw.startswith(("#", "javascript:", "mailto:", "tel:", "data:")):
        return None

    joined = urljoin(base_url, raw) if base_url else raw
    parsed = urlparse(joined)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES or not parsed.hostname:
        return None

    host = parsed.hostname.lower()
    try:
        port = parsed.port
    except ValueError:
        return None

    netloc = f"[{host}]" if ":" in host else host
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{netloc}:{port}"

    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    filtered_qs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_PARAMS
    ]
    filtered_qs.sort()
    query = urlencode(filtered_qs, doseq=True)

    return urlunparse((scheme, netloc, path, "", query, ""))


def is_same_domain(url_a: str, url_b: str) -> bool:
    """Check whether two URLs share the same hostname (ignoring leading www.)."""
    host_a = (urlparse(url_a).hostname or "").lower().removeprefix("www.")
    host_b = (urlparse(url_b).hostname or "").lower().removeprefix("www.")
    return bool(host_a and host_a == host_b)
