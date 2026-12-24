"""Configuration models and structured logging setup for the extraction pipeline."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class CrawlerSettings:
    """Browser, timing, retry, crawling, and compliance settings."""

    headless: bool = True
    page_timeout_ms: int = 45_000
    wait_for_timeout_ms: int = 15_000
    wait_until: str = "domcontentloaded"
    wait_for_content: bool = True
    delay_before_return_s: float = 1.0

    # Lazy loading / infinite scroll controls
    scan_full_page: bool = True
    scroll_delay_s: float = 0.35
    max_scroll_steps: int = 6

    # Retry & exponential backoff
    max_retries: int = 2
    backoff_base_s: float = 1.0
    backoff_max_s: float = 10.0

    # Deep crawl & discovery
    max_depth: int = 0
    max_pages: int = 1
    discover_sitemap: bool = False
    same_domain_only: bool = True
    rate_limit_delay_s: float = 0.5

    # Access & compliance
    respect_robots_txt: bool = True
    robots_timeout_s: float = 8.0
    sitemap_timeout_s: float = 10.0
    user_agent: str = "WebDataExtractorBot/1.0 (+https://github.com/unclecode/crawl4ai)"
    bypass_cache: bool = True
    capture_network_requests: bool = True
    max_html_chars: int = 5_000_000

    # Security (SSRF protection enabled by default)
    allow_private_networks: bool = False

    # Heavy optional debug captures (disabled in processed output by default)
    include_screenshot: bool = False
    include_pdf: bool = False
    include_mhtml: bool = False
    include_raw_html: bool = False


@dataclass(slots=True)
class NetworkFilterSettings:
    """Filtering and bounding settings for captured network events."""

    max_body_chars: int = 250_000
    max_useful_responses: int = 15
    max_stored_payload_items: int = 50
    max_text_preview_chars: int = 1_500


@dataclass(slots=True)
class LLMSettings:
    """Optional schema-based LLM fallback configuration."""

    enabled: bool = False
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "openai/gpt-4o-mini"))
    api_key: str | None = field(
        default_factory=lambda: os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("GROQ_API_KEY")
    )
    min_deterministic_entities: int = 1
    max_input_chars: int = 12_000


@dataclass(slots=True)
class PipelineConfig:
    """Top-level configuration for the end-to-end extraction pipeline."""

    crawler: CrawlerSettings = field(default_factory=CrawlerSettings)
    network: NetworkFilterSettings = field(default_factory=NetworkFilterSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    output_path: Path = Path("output.json")
    raw_output_path: Path | None = None
    compact_json: bool = False
    log_level: str = "INFO"


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure structured logging for the pipeline."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        force=True,
    )
    # Keep third-party HTTP/Playwright loggers reasonably quiet unless DEBUG
    if numeric_level > logging.DEBUG:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
    return logging.getLogger("web_crawl")
