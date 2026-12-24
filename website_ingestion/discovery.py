"""Universal website onboarding identity resolution and page discovery."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from web_crawl.crawler import RobotsManager, discover_sitemap_urls
from web_crawl.url_validator import canonicalize_url, is_same_domain, validate_url

from .frontier import CrawlFrontier

_PAGINATION_TEXT_RE = re.compile(r"^(?:next|next\s+page|more|load\s+more|»|›|\d+)$", re.IGNORECASE)


@dataclass(slots=True)
class WebsiteIdentity:
    website_id: str
    root_url: str
    canonical_root_url: str
    domain: str


def derive_website_identity(
    raw_url: str,
    *,
    tenant_id: str = "default",
    explicit_website_id: str | None = None,
    allow_private_networks: bool = False,
    resolve_dns: bool | None = None,
) -> WebsiteIdentity:
    """Validate a single user-provided URL and derive stable canonical identity."""
    effective_resolve_dns = (not allow_private_networks) if resolve_dns is None else resolve_dns
    validated = validate_url(
        raw_url,
        allow_private_networks=allow_private_networks,
        resolve_dns=effective_resolve_dns,
    )
    parsed = urlparse(validated)
    domain = (parsed.hostname or "").lower().removeprefix("www.")
    canonical_root = canonicalize_url(f"{parsed.scheme}://{parsed.netloc}/") or validated

    if explicit_website_id and explicit_website_id.strip():
        website_id = explicit_website_id.strip()
    else:
        slug = re.sub(r"[^a-z0-9]+", "-", domain).strip("-")[:32] or "site"
        digest = hashlib.sha256(f"{tenant_id}:{canonical_root}".encode("utf-8")).hexdigest()[:10]
        website_id = f"{slug}-{digest}"

    return WebsiteIdentity(
        website_id=website_id,
        root_url=validated,
        canonical_root_url=canonical_root,
        domain=domain,
    )


async def seed_frontier_from_sitemaps(
    frontier: CrawlFrontier,
    *,
    root_url: str,
    robots: RobotsManager,
    max_sitemap_urls: int = 100,
    allow_private_networks: bool = False,
    user_agent: str = "WebDataExtractorBot/1.0",
) -> list[str]:
    """Discover URLs from robots.txt Sitemap directives and /sitemap.xml (including sitemap indexes)."""
    discovered = await discover_sitemap_urls(
        root_url,
        robots_manager=robots,
        max_urls=max_sitemap_urls,
        user_agent=user_agent,
        allow_private_networks=allow_private_networks,
    )
    added: list[str] = []
    for sm_url in discovered:
        if frontier.add(sm_url, base_url=root_url, depth=1, source="sitemap"):
            added.append(sm_url)
    return added


def extract_categorized_links_from_html(
    html: str,
    *,
    base_url: str,
) -> list[dict[str, str]]:
    """Extract nav, footer, pagination, canonical, and main-content links with anchor text."""
    if not html:
        return []
    soup = BeautifulSoup(html, "lxml")
    found: list[dict[str, str]] = []
    seen: set[str] = set()

    # Check <link rel="next"> pagination hints
    for link_tag in soup.find_all("link", href=True):
        rels = [r.lower() for r in (link_tag.get("rel") or [])]
        if "next" in rels:
            href = urljoin(base_url, str(link_tag["href"]))
            canon = canonicalize_url(href, base_url=base_url)
            if canon and canon not in seen and is_same_domain(canon, base_url):
                seen.add(canon)
                found.append({"url": canon, "text": "next", "source": "pagination"})

    for anchor in soup.find_all("a", href=True):
        raw_href = str(anchor.get("href") or "").strip()
        if not raw_href or raw_href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        canon = canonicalize_url(raw_href, base_url=base_url)
        if not canon or canon in seen:
            continue
        if not is_same_domain(canon, base_url):
            continue

        text = " ".join(anchor.get_text(" ", strip=True).split())[:160]
        rel_vals = [r.lower() for r in (anchor.get("rel") or [])]

        # Determine structural region (nav, footer, pagination, or content)
        source = "content"
        if "next" in rel_vals or (text and _PAGINATION_TEXT_RE.match(text)):
            source = "pagination"
        elif anchor.find_parent(["nav", "header"]) is not None:
            source = "nav"
        elif anchor.find_parent("footer") is not None:
            source = "footer"

        seen.add(canon)
        found.append({"url": canon, "text": text, "source": source})

    return found
