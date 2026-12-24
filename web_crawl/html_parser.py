"""Website-independent HTML cleaning, main-content extraction, link discovery, and card extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Tag

from .url_validator import canonicalize_url, is_same_domain

BOILERPLATE_TAGS = ("script", "style", "noscript", "svg", "template", "iframe", "canvas")
CHROME_TAGS = ("nav", "footer", "aside")

CHROME_ROLE_VALUES = {"navigation", "banner", "contentinfo", "complementary", "dialog", "alertdialog"}

CHROME_CLASS_ID_RE = re.compile(
    r"(?:^|[\s_-])("
    r"navbar|nav-bar|navigation|site-header|main-header|top-bar|topbar|"
    r"site-footer|main-footer|footer|sidebar|side-bar|breadcrumb|breadcrumbs|"
    r"cookie|consent|gdpr|banner|popup|modal|toast|toaster|drawer|menu-overlay|"
    r"skip-link|sr-only|visually-hidden|social-links|newsletter-popup"
    r")(?:$|[\s_-])",
    re.IGNORECASE,
)

EXCLUDED_LINK_PATH_PATTERNS = re.compile(
    r"(?:/(?:login|signin|sign-in|signup|sign-up|register|logout|signout|"
    r"forgot-password|reset-password|privacy|terms|cookie-policy|legal|"
    r"cart|checkout|account|settings|wp-admin|wp-login|_next/static)(?:/|$))",
    re.IGNORECASE,
)

_PRICE_RE = re.compile(
    r"(?:(?:\$|€|£|¥|₹|USD|EUR|GBP|THB|AUD|CAD)\s*\d[\d,]*(?:\.\d{1,2})?|"
    r"\d[\d,]*(?:\.\d{1,2})?\s*(?:USD|EUR|GBP|THB)|\bFree\b)",
    re.IGNORECASE,
)

_RATING_RE = re.compile(r"\b([0-5](?:\.\d{1,2})?)\s*(?:★|⭐|/5|out of 5|stars?)\b", re.IGNORECASE)
_REVIEWS_RE = re.compile(r"\(?\s*(\d[\d,]*)\s*(?:reviews?|ratings?)\s*\)?", re.IGNORECASE)
_LEVEL_RE = re.compile(r"\b(beginner|intermediate|advanced|all\s+levels|expert|foundations?)\b", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class ParsedHTMLResult:
    title: str | None = None
    headings: list[dict[str, str]] = field(default_factory=list)
    main_text: str = ""
    paragraphs: list[str] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    relevant_internal_links: list[dict[str, str]] = field(default_factory=list)
    all_internal_urls: list[str] = field(default_factory=list)


def _clean_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text or "").strip()


def _is_hidden_element(tag: Tag) -> bool:
    if not isinstance(tag, Tag) or tag.attrs is None:
        return False
    if tag.has_attr("hidden"):
        return True
    if str(tag.get("aria-hidden", "")).lower() == "true":
        return True
    style = str(tag.get("style", "")).lower().replace(" ", "")
    if "display:none" in style or "visibility:hidden" in style:
        return True
    return False


def _is_chrome_element(tag: Tag) -> bool:
    if not isinstance(tag, Tag) or tag.attrs is None:
        return False
    if tag.name in CHROME_TAGS:
        return True
    role = str(tag.get("role", "")).lower()
    if role in CHROME_ROLE_VALUES:
        return True
    # Strip top-level <header> when it sits directly under body/wrapper and contains nav links
    if tag.name == "header" and not tag.find_parent("article"):
        if tag.find("nav") or len(tag.find_all("a")) >= 3:
            return True
    classes = " ".join(tag.get("class") or []) if isinstance(tag.get("class"), list) else str(tag.get("class") or "")
    ident = f"{classes} {tag.get('id') or ''}"
    if ident.strip() and CHROME_CLASS_ID_RE.search(ident):
        # Avoid stripping a main content container that happens to mention "banner"
        if tag.name not in ("main", "article", "body", "html"):
            return True
    return False


def _extract_links(soup: BeautifulSoup, base_url: str) -> tuple[list[dict[str, str]], list[str]]:
    relevant: list[dict[str, str]] = []
    all_internal: list[str] = []
    seen_relevant: set[str] = set()
    seen_all: set[str] = set()
    canonical_base = canonicalize_url(base_url)

    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href") or "").strip()
        canon = canonicalize_url(href, base_url=base_url)
        if not canon or not is_same_domain(canon, base_url):
            continue
        if canon == canonical_base:
            continue

        path = urlparse(canon).path.lower()
        if any(path.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js", ".pdf", ".zip", ".ico")):
            continue

        if canon not in seen_all:
            seen_all.add(canon)
            all_internal.append(canon)

        if EXCLUDED_LINK_PATH_PATTERNS.search(path):
            continue

        anchor_text = _clean_text(anchor.get_text(" ", strip=True))
        if not anchor_text:
            anchor_text = _clean_text(str(anchor.get("aria-label") or anchor.get("title") or ""))

        if canon not in seen_relevant:
            seen_relevant.add(canon)
            relevant.append(
                {
                    "url": canon,
                    "text": anchor_text[:120] if anchor_text else path,
                }
            )

    return relevant[:50], all_internal[:100]


def _pick_main_container(soup: BeautifulSoup) -> Tag:
    """Locate the primary content container after boilerplate removal."""
    for selector in ("main", "[role='main']", "article"):
        found = soup.select_one(selector)
        if found and len(_clean_text(found.get_text(" ", strip=True))) >= 40:
            return found

    body = soup.body or soup
    best_node: Tag = body
    best_score = 0.0

    for candidate in body.find_all(["section", "div"], recursive=True):
        text = _clean_text(candidate.get_text(" ", strip=True))
        text_len = len(text)
        if text_len < 80:
            continue
        link_text_len = sum(len(_clean_text(a.get_text(" ", strip=True))) for a in candidate.find_all("a"))
        link_density = link_text_len / max(text_len, 1)
        # Prefer substantial containers with reasonable link density
        score = text_len * (1.0 - min(link_density, 0.85))
        if score > best_score:
            best_score = score
            best_node = candidate

    return best_node


def _extract_tables(container: Tag) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    for table in container.find_all("table"):
        headers = [_clean_text(th.get_text(" ", strip=True)) for th in table.find_all("th")]
        rows: list[list[str] | dict[str, str]] = []
        for tr in table.find_all("tr"):
            cells = [_clean_text(td.get_text(" ", strip=True)) for td in tr.find_all("td")]
            if not any(cells):
                continue
            if headers and len(headers) == len(cells):
                rows.append(dict(zip(headers, cells)))
            else:
                rows.append(cells)
        if rows:
            tables.append({"headers": headers, "rows": rows[:50]})
    return tables[:10]


def _extract_card_entity(card: Tag, *, base_url: str, source_url: str) -> dict[str, Any] | None:
    """Extract a generic business entity from a repeating card/item element."""
    heading_el = card.find(["h1", "h2", "h3", "h4", "h5"])
    title = _clean_text(heading_el.get_text(" ", strip=True)) if heading_el else ""

    # Fallback: strong/bold title inside an anchor card if no heading tag exists
    if not title:
        for candidate_el in card.find_all(["strong", "b", "p", "span"], limit=4):
            cand_text = _clean_text(candidate_el.get_text(" ", strip=True))
            if 4 <= len(cand_text) <= 120 and not _PRICE_RE.fullmatch(cand_text):
                title = cand_text
                break

    if not title or len(title) < 3 or len(title) > 180:
        return None

    full_text = _clean_text(card.get_text(" | ", strip=True))
    if len(full_text) < len(title) + 5:
        return None

    # Link resolution
    link_url: str | None = None
    if card.name == "a" and card.get("href"):
        link_url = canonicalize_url(str(card["href"]), base_url=base_url)
    else:
        anchor = card.find("a", href=True)
        if anchor:
            link_url = canonicalize_url(str(anchor["href"]), base_url=base_url)

    # Image resolution
    img_url: str | None = None
    img = card.find("img")
    if img:
        raw_src = img.get("src") or img.get("data-src") or img.get("data-lazy-src")
        if not raw_src and img.get("srcset"):
            raw_src = str(img["srcset"]).split(",")[0].strip().split(" ")[0]
        if isinstance(raw_src, str) and raw_src.strip() and not raw_src.startswith("data:"):
            img_url = urljoin(base_url, raw_src.strip())

    # Description: longest meaningful paragraph/div text distinct from title
    description: str | None = None
    for p in card.find_all(["p", "div", "span"]):
        if heading_el and (p == heading_el or heading_el in p.parents or p in heading_el.parents):
            continue
        # Only inspect leaf-ish blocks
        if p.find(["p", "h1", "h2", "h3", "h4", "ul", "ol"]):
            continue
        txt = _clean_text(p.get_text(" ", strip=True))
        if (
            len(txt) >= 25
            and txt != title
            and not _PRICE_RE.fullmatch(txt)
            and (description is None or len(txt) > len(description))
        ):
            description = txt[:400]

    # Price, rating, review count, level
    price_match = _PRICE_RE.search(full_text)
    rating_match = _RATING_RE.search(full_text)
    reviews_match = _REVIEWS_RE.search(full_text)
    level_match = _LEVEL_RE.search(full_text)

    # Require at least one concrete secondary signal (price, image, description, rating, or detail link)
    signals = sum(
        bool(x)
        for x in (price_match, img_url, description, rating_match, level_match, link_url)
    )
    if signals < 2:
        return None

    # Infer generic entity type from link path or page URL
    url_hint = f"{link_url or ''} {source_url}".lower()
    if any(w in url_hint for w in ("course", "class", "lesson", "bootcamp", "academy")):
        entity_type = "course"
    elif any(w in url_hint for w in ("product", "shop", "store", "item")):
        entity_type = "product"
    elif any(w in url_hint for w in ("blog", "article", "post", "news")):
        entity_type = "article"
    elif any(w in url_hint for w in ("service", "plan", "pricing")):
        entity_type = "service"
    elif any(w in url_hint for w in ("coach", "trainer", "team", "instructor")):
        entity_type = "person"
    else:
        entity_type = "offering" if price_match else "item"

    entity: dict[str, Any] = {
        "entity_type": entity_type,
        "name": title,
        "extraction_source": "html_cards",
        "source_url": source_url,
    }
    if description:
        entity["description"] = description
    if price_match:
        entity["price"] = price_match.group(0).strip()
    if img_url:
        entity["image"] = img_url
    if link_url:
        entity["url"] = link_url
    if rating_match:
        try:
            entity["rating"] = float(rating_match.group(1))
        except ValueError:
            pass
    if reviews_match:
        try:
            entity["review_count"] = int(reviews_match.group(1).replace(",", ""))
        except ValueError:
            pass
    if level_match:
        entity["level"] = level_match.group(1).strip().title()

    # Collect short badge/tag texts (category/topic chips)
    badges: list[str] = []
    for badge_el in card.find_all(["span", "small", "div"]):
        if badge_el.find(["h1", "h2", "h3", "h4", "p", "img", "a"]):
            continue
        btxt = _clean_text(badge_el.get_text(" ", strip=True))
        if (
            2 <= len(btxt) <= 30
            and btxt != title
            and not _PRICE_RE.search(btxt)
            and not _RATING_RE.search(btxt)
            and not _REVIEWS_RE.search(btxt)
            and not any(ch.isdigit() for ch in btxt)
            and btxt.lower() not in {"view", "view course", "learn more", "enroll", "buy now", "details", "read more", "free"}
            and btxt not in badges
        ):
            badges.append(btxt)
    if badges:
        if level_match:
            lvl_low = level_match.group(1).strip().lower()
            badges = [b for b in badges if b.lower() != lvl_low]
        if badges:
            entity["category"] = badges[0]
            if len(badges) > 1:
                entity["categories"] = badges[:5]

    return entity


def _extract_repeating_cards(container: Tag, *, base_url: str, source_url: str) -> list[dict[str, Any]]:
    """Detect repeating sibling card containers generically without domain-specific selectors."""
    extracted: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    # Strategy 1: Semantic <article> elements
    articles = container.find_all("article")
    if len(articles) >= 1:
        for art in articles[:50]:
            ent = _extract_card_entity(art, base_url=base_url, source_url=source_url)
            if ent and ent["name"].lower() not in seen_titles:
                seen_titles.add(ent["name"].lower())
                extracted.append(ent)

    # Strategy 2: Repeating sibling groups (grid/list of <div>, <li>, or <a> cards)
    candidate_parents = container.find_all(["div", "ul", "ol", "section"])
    for parent in candidate_parents:
        direct_children = [
            child
            for child in parent.find_all(recursive=False)
            if isinstance(child, Tag) and child.name in ("div", "li", "a", "article")
        ]
        if len(direct_children) < 2:
            continue

        # Check structural similarity: children share tag name and at least 2 contain headings or images+links
        tag_counts: dict[str, list[Tag]] = {}
        for ch in direct_children:
            tag_counts.setdefault(ch.name, []).append(ch)

        for _tag_name, siblings in tag_counts.items():
            if len(siblings) < 2:
                continue
            card_like = [
                s
                for s in siblings
                if (s.find(["h2", "h3", "h4"]) is not None or (s.find("img") is not None and (s.name == "a" or s.find("a") is not None)))
                and len(_clean_text(s.get_text(" ", strip=True))) <= 1200
            ]
            if len(card_like) < 2:
                continue
            for card in card_like[:50]:
                ent = _extract_card_entity(card, base_url=base_url, source_url=source_url)
                if ent and ent["name"].lower() not in seen_titles:
                    seen_titles.add(ent["name"].lower())
                    extracted.append(ent)

    return extracted


def parse_html_content(html: str, *, base_url: str) -> ParsedHTMLResult:
    """Clean boilerplate HTML and extract main content, links, tables, and generic card entities."""
    result = ParsedHTMLResult()
    if not html or not html.strip():
        return result

    soup = BeautifulSoup(html, "lxml")

    if soup.title and soup.title.string:
        result.title = _clean_text(soup.title.string)

    # Extract internal links before stripping nav/footer so deep-crawl discovery sees full site structure
    relevant_links, all_internal = _extract_links(soup, base_url=base_url)
    result.relevant_internal_links = relevant_links
    result.all_internal_urls = all_internal

    # Remove non-content & hidden boilerplate
    for tag in soup.find_all(BOILERPLATE_TAGS):
        tag.decompose()

    # Collect hidden/chrome elements first to avoid mutating while iterating
    to_remove: list[Tag] = []
    for tag in soup.find_all(True):
        if _is_hidden_element(tag) or _is_chrome_element(tag):
            to_remove.append(tag)
    for tag in to_remove:
        if tag.parent is not None:
            tag.decompose()

    main_container = _pick_main_container(soup)

    # Headings
    seen_headings: set[tuple[str, str]] = set()
    for h in main_container.find_all(["h1", "h2", "h3"]):
        htxt = _clean_text(h.get_text(" ", strip=True))
        if htxt and (h.name, htxt) not in seen_headings:
            seen_headings.add((h.name, htxt))
            result.headings.append({"level": h.name, "text": htxt})

    # Clean paragraphs / meaningful text blocks
    paragraphs: list[str] = []
    seen_para: set[str] = set()
    for el in main_container.find_all(["h1", "h2", "h3", "p", "li"]):
        # Avoid duplicating text from nested block containers
        if el.name == "li" and el.find(["p", "h2", "h3"]):
            continue
        txt = _clean_text(el.get_text(" ", strip=True))
        if len(txt) >= 15 and txt not in seen_para:
            seen_para.add(txt)
            paragraphs.append(txt)

    if paragraphs:
        result.paragraphs = paragraphs[:80]
        result.main_text = "\n\n".join(result.paragraphs)
    else:
        result.main_text = _clean_text(main_container.get_text(" ", strip=True))[:8000]

    result.tables = _extract_tables(main_container)
    result.entities = _extract_repeating_cards(main_container, base_url=base_url, source_url=base_url)

    return result
