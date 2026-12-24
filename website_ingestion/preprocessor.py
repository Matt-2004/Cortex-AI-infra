"""Content preprocessor converting raw crawl output into the Universal Intermediate Representation."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from intent_classification.context import detect_query_language
from web_crawl.url_validator import canonicalize_url

from .discovery import extract_categorized_links_from_html
from .schemas import CrawlPageIR, PageContentIR, PageMetadataIR

_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:all rights reserved|copyright\s*©?|privacy policy|terms of service|cookie preferences|"
    r"accept all cookies|subscribe to our newsletter|follow us on|skip to (?:main )?content|"
    r"back to top|sign in|log in|create account)\b",
    re.IGNORECASE,
)


def make_page_id(website_id: str, canonical_url: str) -> str:
    digest = hashlib.sha256(f"{website_id}:{canonical_url}".encode("utf-8")).hexdigest()[:16]
    return f"page_{digest}"


def _deduplicate_lines(text: str) -> str:
    """Remove repeated boilerplate lines while preserving exact wording and paragraph structure."""
    seen: set[str] = set()
    kept: list[str] = []
    for raw_line in (text or "").splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line:
            continue
        low = line.lower()
        if len(line) < 90 and _BOILERPLATE_LINE_RE.match(low):
            continue
        # Only deduplicate short repeated chrome/nav lines; preserve longer prose verbatim
        if len(line) < 120:
            if low in seen:
                continue
            seen.add(low)
        kept.append(line)
    return "\n\n".join(kept)


def _build_markdown(
    *,
    title: str | None,
    headings: list[dict[str, str]],
    cleaned_text: str,
    tables: list[dict[str, Any]],
) -> str:
    parts: list[str] = []
    if title:
        parts.append(f"# {title}")
    if cleaned_text:
        parts.append(cleaned_text)
    elif headings:
        for h in headings:
            lvl = int(str(h.get("level", "h2")).lstrip("hH") or 2)
            parts.append(f"{'#' * max(1, min(6, lvl))} {h.get('text', '')}")
    for tbl in tables:
        headers = tbl.get("headers") or []
        rows = tbl.get("rows") or []
        if headers:
            parts.append("| " + " | ".join(str(h) for h in headers) + " |")
            parts.append("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            if isinstance(row, list):
                parts.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n\n".join(p for p in parts if p).strip()


def _extract_images_and_lang(html: str, base_url: str) -> tuple[list[str], str | None]:
    if not html:
        return [], None
    soup = BeautifulSoup(html, "lxml")
    html_tag = soup.find("html")
    lang_attr: str | None = None
    if html_tag and html_tag.get("lang"):
        raw_lang = str(html_tag["lang"]).strip().lower().split("-")[0]
        if raw_lang and len(raw_lang) in (2, 3):
            lang_attr = raw_lang

    images: list[str] = []
    seen: set[str] = set()
    for img in soup.find_all("img", src=True):
        src = str(img.get("src") or "").strip()
        if not src or src.startswith("data:"):
            continue
        abs_url = urljoin(base_url, src)
        if abs_url not in seen:
            seen.add(abs_url)
            images.append(abs_url)
            if len(images) >= 30:
                break
    return images, lang_attr


def compute_page_content_hash(
    *,
    title: str | None,
    cleaned_text: str,
    structured_data: list[dict[str, Any]],
    tables: list[dict[str, Any]],
) -> str:
    payload = {
        "title": (title or "").strip(),
        "text": cleaned_text,
        "entities": structured_data,
        "tables": tables,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def build_page_ir(
    *,
    website_id: str,
    tenant_id: str,
    source_url: str,
    processed: dict[str, Any],
    raw_html: str = "",
    anchor_text: str | None = None,
    depth: int = 0,
    etag: str | None = None,
    last_modified: str | None = None,
    extraction_version: str = "v1",
) -> CrawlPageIR:
    """Transform `web_crawl` processed output into a deterministic `CrawlPageIR`."""
    final_url = processed.get("final_url") or source_url
    canonical = canonicalize_url(final_url) or final_url
    page_id = make_page_id(website_id, canonical)

    main_content = processed.get("main_content") or {}
    page_meta = processed.get("page_metadata") or {}
    title = main_content.get("title") or page_meta.get("title")
    headings = list(main_content.get("headings") or [])
    tables = list(main_content.get("tables") or [])
    raw_text = main_content.get("text") or ""
    cleaned_text = _deduplicate_lines(raw_text)
    structured_entities = list(processed.get("extracted_entities") or [])
    api_data = list(processed.get("useful_api_responses") or [])

    images, html_lang = _extract_images_and_lang(raw_html, canonical)
    # Add entity image URLs without duplicates
    seen_imgs = set(images)
    for ent in structured_entities:
        for key in ("image_url", "image"):
            val = ent.get(key)
            if isinstance(val, str) and val and val not in seen_imgs:
                seen_imgs.add(val)
                images.append(val)

    # Combine categorized HTML links (nav/footer/pagination/content) with extractor links
    categorized_links = extract_categorized_links_from_html(raw_html, base_url=canonical)
    seen_link_urls = {lk["url"] for lk in categorized_links}
    for lk in processed.get("relevant_internal_links") or []:
        u = lk.get("url")
        if u and u not in seen_link_urls:
            seen_link_urls.add(u)
            categorized_links.append({"url": u, "text": lk.get("text", ""), "source": "content"})

    detected_script_lang = detect_query_language(f"{title or ''} {cleaned_text[:600]}")
    language = detected_script_lang if detected_script_lang != "en" else (html_lang or "en")

    markdown = _build_markdown(
        title=title,
        headings=headings,
        cleaned_text=cleaned_text,
        tables=tables,
    )
    content_hash = compute_page_content_hash(
        title=title,
        cleaned_text=cleaned_text,
        structured_data=structured_entities,
        tables=tables,
    )

    return CrawlPageIR(
        website_id=website_id,
        tenant_id=tenant_id,
        page_id=page_id,
        url=final_url,
        canonical_url=canonical,
        title=title,
        anchor_text=anchor_text,
        depth=depth,
        content=PageContentIR(
            markdown=markdown,
            cleaned_text=cleaned_text,
            structured_data=structured_entities,
            api_data=api_data,
            headings=headings,
            tables=tables,
            internal_links=categorized_links,
            images=images,
        ),
        metadata=PageMetadataIR(
            language=language,
            status_code=processed.get("http_status"),
            crawl_status=str(processed.get("crawl_status") or "success"),
            content_hash=content_hash,
            crawl_timestamp=processed.get("crawl_timestamp")
            or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            extraction_version=extraction_version,
            extraction_method=str(processed.get("extraction_method") or "deterministic"),
            etag=etag,
            last_modified=last_modified,
            page_metadata=page_meta,
            warnings=list(processed.get("warnings") or []),
            errors=list(processed.get("errors") or []),
        ),
    )
