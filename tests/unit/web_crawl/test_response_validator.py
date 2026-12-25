"""Unit tests for independent HTTP status, error page, auth, and empty page validation."""

from __future__ import annotations

from web_crawl.response_validator import CrawlStatus, validate_response


def test_http_404_overrides_crawl4ai_success_true() -> None:
    res = validate_response(
        source_url="https://example.com/courses%20--screenshot",
        final_url="https://example.com/courses%20--screenshot",
        status_code=404,
        crawl4ai_success=True,
        title="404: This page could not be found.",
        main_text="404 This page could not be found.",
    )
    assert res.crawl_status == CrawlStatus.HTTP_ERROR
    assert res.http_status == 404
    assert res.is_valid is False
    assert res.is_retryable is False
    assert any("overridden" in w for w in res.warnings)


def test_http_503_is_marked_retryable() -> None:
    res = validate_response(
        source_url="https://example.com/courses",
        final_url="https://example.com/courses",
        status_code=503,
        crawl4ai_success=True,
        main_text="Service Temporarily Unavailable",
    )
    assert res.crawl_status == CrawlStatus.HTTP_ERROR
    assert res.is_valid is False
    assert res.is_retryable is True


def test_http_401_detected_as_auth_required() -> None:
    res = validate_response(
        source_url="https://example.com/dashboard",
        final_url="https://example.com/dashboard",
        status_code=401,
        crawl4ai_success=True,
    )
    assert res.crawl_status == CrawlStatus.AUTH_REQUIRED
    assert res.auth_detected is True
    assert res.is_valid is False


def test_redirect_to_login_detected_as_auth_required() -> None:
    res = validate_response(
        source_url="https://example.com/private-courses",
        final_url="https://example.com/login?next=/private-courses",
        status_code=302,
        redirected_status_code=200,
        crawl4ai_success=True,
        title="Sign In",
        main_text="Please sign in to access your courses.",
    )
    assert res.crawl_status == CrawlStatus.AUTH_REQUIRED
    assert res.http_status == 200
    assert res.is_valid is False


def test_soft_404_with_http_200_detected() -> None:
    res = validate_response(
        source_url="https://example.com/missing",
        final_url="https://example.com/missing",
        status_code=200,
        crawl4ai_success=True,
        title="404: This page could not be found.",
        main_text="404 This page could not be found.",
        has_useful_data=False,
    )
    assert res.crawl_status == CrawlStatus.SOFT_404
    assert res.is_valid is False


def test_empty_page_detected_and_retryable() -> None:
    res = validate_response(
        source_url="https://example.com/spa",
        final_url="https://example.com/spa",
        status_code=200,
        crawl4ai_success=True,
        main_text="   ",
        has_useful_data=False,
    )
    assert res.crawl_status == CrawlStatus.EMPTY_PAGE
    assert res.is_valid is False
    assert res.is_retryable is True


def test_valid_page_succeeds() -> None:
    res = validate_response(
        source_url="https://example.com/courses",
        final_url="https://example.com/courses",
        status_code=200,
        crawl4ai_success=True,
        title="Browse Courses",
        main_text="Explore structured fitness courses designed by certified trainers across strength, yoga, and nutrition.",
        has_useful_data=True,
    )
    assert res.crawl_status == CrawlStatus.SUCCESS
    assert res.is_valid is True
    assert res.errors == []
