"""Unit tests for URL validation, CLI flag separation, canonicalization, and SSRF protection."""

from __future__ import annotations

import socket
import pytest

from web_crawl.main import build_arg_parser
from web_crawl.url_validator import (
    URLValidationError,
    canonicalize_url,
    is_same_domain,
    split_url_and_stray_flags,
    validate_url,
)


def test_split_url_and_stray_flags_separates_screenshot_flag() -> None:
    url, stray = split_url_and_stray_flags("https://fit-lab-psi.vercel.app/courses --screenshot --mhtml")
    assert url == "https://fit-lab-psi.vercel.app/courses"
    assert stray == ["--screenshot", "--mhtml"]


def test_argparse_separates_cli_flags_from_url() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(["https://fit-lab-psi.vercel.app/courses", "--screenshot", "-o", "out.json"])
    assert args.url == "https://fit-lab-psi.vercel.app/courses"
    assert args.screenshot is True
    assert args.output == "out.json"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "--screenshot",
        "https://fit-lab-psi.vercel.app/courses --screenshot",
        "https://fit-lab-psi.vercel.app/courses/--screenshot",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "ftp://example.com/file.txt",
        "https://user:pass@example.com/secret",
        "https://not_a_valid_host",
        "https://example.com:99999/test",
    ],
)
def test_validate_url_rejects_malformed_or_flag_polluted_urls(bad_url: str) -> None:
    with pytest.raises(URLValidationError):
        validate_url(bad_url, resolve_dns=False)


@pytest.mark.parametrize(
    "ssrf_url",
    [
        "http://localhost/admin",
        "http://127.0.0.1:8000/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://192.168.1.10/router",
        "http://172.16.0.5/service",
        "http://[::1]/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://service.internal/api",
        "http://0.0.0.0/",
    ],
)
def test_validate_url_blocks_ssrf_targets(ssrf_url: str) -> None:
    with pytest.raises(URLValidationError):
        validate_url(ssrf_url, resolve_dns=False)


def test_validate_url_blocks_dns_resolving_to_private_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(host, port, type=0):  # noqa: A002
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(URLValidationError, match="SSRF"):
        validate_url("https://rebind.example.com/test", resolve_dns=True)


def test_validate_url_normalizes_valid_public_url() -> None:
    normalized = validate_url("Example.COM:443/courses?page=1#top", resolve_dns=False)
    assert normalized == "https://example.com/courses?page=1"


def test_canonicalize_url_removes_tracking_params_and_normalizes_path() -> None:
    canon = canonicalize_url(
        "/courses/?utm_source=twitter&_rsc=abc12&page=1#section",
        base_url="https://example.com/",
    )
    assert canon == "https://example.com/courses?page=1"
    assert is_same_domain("https://www.example.com/a", "https://example.com/b")
    assert not is_same_domain("https://other.com/a", "https://example.com/b")
