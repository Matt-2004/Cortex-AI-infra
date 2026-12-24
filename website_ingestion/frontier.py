"""Prioritized crawl frontier with multi-signal scoring and crawl-trap detection."""

from __future__ import annotations

import heapq
import re
from collections import Counter
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlparse

from web_crawl.url_validator import canonicalize_url, is_same_domain

# Multi-signal priority keywords (combined with anchor text, depth, sitemap & content signals)
_HIGH_VALUE_POLICY_RE = re.compile(
    r"(policy|policies|refund|return|shipping|delivery|cancel|cancellation|privacy|terms|"
    r"conditions|faq|help|support|warranty|guarantee|payment|billing|contact|hours|"
    r"นโยบาย|คืนสินค้า|คืนเงิน|ติดต่อ|คำถามที่พบบ่อย|政策|退货|退款|隐私|条款|常见问题)",
    re.IGNORECASE,
)

_GENERAL_INFO_RE = re.compile(r"(about|company|story|team|mission|careers|blog|news)", re.IGNORECASE)

_HIGH_VALUE_ENTITY_RE = re.compile(
    r"(product|products|shop|store|catalog|catalogue|collection|collections|course|courses|"
    r"class|classes|program|programs|service|services|pricing|plans|membership|memberships|"
    r"room|rooms|hotel|hotels|menu|dishes|event|events|vehicle|vehicles|fleet|property|"
    r"properties|listing|listings|item|items|packages|spaces|category|categories|all-|"
    r"สินค้า|คอร์ส|บริการ|ราคา|แพ็กเกจ|商品|课程|服务|价格|套餐|房间)",
    re.IGNORECASE,
)

_LOW_VALUE_OR_TRAP_PATH_RE = re.compile(
    r"(?:/(?:login|signin|sign-in|signup|sign-up|register|logout|cart|checkout|account|"
    r"profile|dashboard|admin|wp-admin|wp-login|wp-json|feed|rss|tag|tags|author|search|"
    r"print|share|cdn-cgi|_next/static|_next/image)(?:/|$))",
    re.IGNORECASE,
)

_BINARY_EXT_RE = re.compile(
    r"\.(?:jpg|jpeg|png|gif|webp|avif|svg|ico|bmp|pdf|zip|gz|tar|mp4|webm|mp3|wav|woff|woff2|ttf|css|js|xml)$",
    re.IGNORECASE,
)

# Calendar / date archive trap (e.g. /2024/03/15/ or /calendar/2027/09)
_CALENDAR_LOOP_RE = re.compile(r"/(?:19|20)\d{2}/(?:0?[1-9]|1[0-2])(?:/(?:0?[1-9]|[12]\d|3[01]))?(?:/|$)")
_PAGINATION_PARAM_RE = re.compile(r"^(?:page|p|pg|paged|offset|start)$", re.IGNORECASE)
_PAGINATION_PATH_RE = re.compile(r"/page/(\d+)(?:/|$)", re.IGNORECASE)
_CALENDAR_PARAM_KEYS = {"year", "month", "day", "date", "cal", "calendar"}
_SORT_FILTER_NOISE_KEYS = {"sort", "order", "dir", "orderby", "view", "display", "limit", "per_page"}


@dataclass(order=True, slots=True)
class FrontierItem:
    """Min-heap entry (lower `neg_priority` = crawled sooner)."""

    neg_priority: float
    depth: int
    seq: int
    url: str
    canonical_url: str
    anchor_text: str
    source: str  # root | sitemap | nav | footer | content | pagination | detail


class CrawlFrontier:
    """Priority-ordered URL frontier with cycle, trap, pagination, and query-explosion guards."""

    def __init__(
        self,
        *,
        root_url: str,
        max_depth: int = 3,
        max_pages: int = 50,
        same_domain_only: bool = True,
        follow_pagination: bool = True,
        max_pagination_pages: int = 5,
        max_query_variants_per_path: int = 4,
    ) -> None:
        self.root_url = root_url
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.same_domain_only = same_domain_only
        self.follow_pagination = follow_pagination
        self.max_pagination_pages = max_pagination_pages
        self.max_query_variants_per_path = max_query_variants_per_path

        self._heap: list[FrontierItem] = []
        self._seen: set[str] = set()
        self._visited: set[str] = set()
        self._path_query_counts: Counter[str] = Counter()
        self._seq: int = 0
        self.traps_skipped: int = 0

    @property
    def discovered_count(self) -> int:
        return len(self._seen)

    @property
    def visited_count(self) -> int:
        return len(self._visited)

    def __len__(self) -> int:
        return len(self._heap)

    def _is_crawl_trap(self, canonical_url: str) -> tuple[bool, str | None]:
        parsed = urlparse(canonical_url)
        path = parsed.path or "/"

        if _BINARY_EXT_RE.search(path):
            return True, "binary_asset"
        if _LOW_VALUE_OR_TRAP_PATH_RE.search(path):
            return True, "auth_or_utility_path"
        if _CALENDAR_LOOP_RE.search(path):
            return True, "calendar_archive_loop"

        # Repeated path segment trap (e.g. /a/b/a/b/c or /x/x/x)
        segments = [s for s in path.split("/") if s]
        if len(segments) >= 4:
            for i in range(len(segments) - 3):
                if segments[i : i + 2] == segments[i + 2 : i + 4]:
                    return True, "repeated_path_segments"
        if len(segments) >= 6:
            seg_counts = Counter(segments)
            if any(c >= 3 for c in seg_counts.values()):
                return True, "repeated_path_segments"

        # Pagination path limit (/page/12)
        m_page = _PAGINATION_PATH_RE.search(path)
        if m_page:
            page_num = int(m_page.group(1))
            if not self.follow_pagination or page_num > self.max_pagination_pages:
                return True, "pagination_limit"

        # Query parameter trap guards
        if parsed.query:
            q_pairs = parse_qsl(parsed.query, keep_blank_values=False)
            q_keys = {k.lower() for k, _ in q_pairs}
            if q_keys & _CALENDAR_PARAM_KEYS:
                return True, "calendar_query_loop"
            if len(q_pairs) > 6:
                return True, "excessive_query_params"
            if q_keys and q_keys.issubset(_SORT_FILTER_NOISE_KEYS):
                return True, "sort_only_query"

            for k, v in q_pairs:
                if _PAGINATION_PARAM_RE.match(k):
                    try:
                        p_num = int(v)
                        if not self.follow_pagination or p_num > self.max_pagination_pages:
                            return True, "pagination_limit"
                    except ValueError:
                        pass

            base_path = f"{parsed.scheme}://{parsed.netloc}{path}"
            if self._path_query_counts[base_path] >= self.max_query_variants_per_path:
                return True, "query_variant_explosion"

        return False, None

    def score_url(
        self,
        canonical_url: str,
        *,
        anchor_text: str = "",
        depth: int = 0,
        source: str = "content",
    ) -> float:
        """Compute multi-signal priority score (higher = crawled sooner)."""
        score = 10.0

        source_weights = {
            "root": 100.0,
            "nav": 24.0,
            "footer": 22.0,
            "sitemap": 18.0,
            "detail": 16.0,
            "content": 12.0,
            "pagination": 6.0,
        }
        score += source_weights.get(source, 8.0)

        parsed = urlparse(canonical_url)
        combined_text = f"{parsed.path} {anchor_text}".strip()

        if _HIGH_VALUE_ENTITY_RE.search(combined_text):
            score += 22.0
        if _HIGH_VALUE_POLICY_RE.search(combined_text):
            score += 22.0
        elif _GENERAL_INFO_RE.search(combined_text):
            score += 8.0

        # Prefer cleaner, shallower paths
        path_depth = len([s for s in parsed.path.split("/") if s])
        score -= depth * 4.5
        score -= max(0, path_depth - 2) * 1.5
        if parsed.query:
            score -= 3.0

        return round(score, 3)

    def add(
        self,
        url: str,
        *,
        base_url: str | None = None,
        depth: int = 0,
        anchor_text: str = "",
        source: str = "content",
    ) -> bool:
        """Canonicalize, trap-check, score, and enqueue a URL if unseen and within scope."""
        if depth > self.max_depth:
            return False

        canon = canonicalize_url(url, base_url=base_url or self.root_url)
        if not canon:
            return False
        if self.same_domain_only and not is_same_domain(canon, self.root_url):
            return False
        if canon in self._seen or canon in self._visited:
            return False

        is_trap, _ = self._is_crawl_trap(canon)
        if is_trap and source != "root":
            self.traps_skipped += 1
            return False

        parsed = urlparse(canon)
        if parsed.query:
            base_path = f"{parsed.scheme}://{parsed.netloc}{parsed.path or '/'}"
            self._path_query_counts[base_path] += 1

        priority = self.score_url(canon, anchor_text=anchor_text, depth=depth, source=source)
        self._seen.add(canon)
        self._seq += 1
        heapq.heappush(
            self._heap,
            FrontierItem(
                neg_priority=-priority,
                depth=depth,
                seq=self._seq,
                url=canon,
                canonical_url=canon,
                anchor_text=(anchor_text or "").strip()[:160],
                source=source,
            ),
        )
        return True

    def pop(self) -> FrontierItem | None:
        while self._heap:
            item = heapq.heappop(self._heap)
            if item.canonical_url in self._visited:
                continue
            self._visited.add(item.canonical_url)
            return item
        return None

    def mark_visited(self, url: str) -> None:
        canon = canonicalize_url(url, base_url=self.root_url)
        if canon:
            self._visited.add(canon)
            self._seen.add(canon)
