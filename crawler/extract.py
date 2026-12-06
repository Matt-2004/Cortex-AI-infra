"""
extract.py: read data out of an open page, and recognise result objects in JSON.

This file never navigates or clicks. It only reads what is already on a page.

RECEIVES
  - a Playwright `page` that is already loaded (a search results page or a detail page)
  - `captured`: list of (response_url, parsed_json) the page loaded over the network
  - raw JSON trees (API responses, embedded scripts, JSON-LD) to scan for result objects

RETURNS
  - "items": result objects found in JSON or in the rendered grid, wrapped as
        {"title", "ids", "url", "source", "source_url", "result": <raw object>, "detail": None}
    title / ids / url are derived only to tell items apart and to open their page;
    "result" is kept exactly as the site delivered it.
  - "detail" dict for one page (collect_detail):
        url       final URL after redirects
        title     <title> of the page
        json      network responses that belong to this item  [{url, data}]
        embedded  this item's object inside embedded JSON scripts  [{script, data}]
        jsonld    every schema.org JSON-LD block on the page
        meta      og:/twitter:/product: meta tags, description, keywords, canonical
        variants  variant JSON kept in data-* attributes (color/size/price/stock)  [{attribute, data}]
        options   choices shown on the page (selects, radio groups, swatches)
        text      visible main text, max 5000 chars

How a JSON object is recognised as a result: it has a name-like key (name, title, ...) plus
at least one of image / price / description / date. Works for products, movies, recipes, ...
"""

import json
import re
from typing import Optional
from urllib.parse import urldefrag, urljoin

MAX_JSON_BYTES = 2_000_000
MAX_TEXT_CHARS = 5000


# --------------------------------------------------------------------------
# Small helpers (used by every module)
# --------------------------------------------------------------------------

def normalize_url(url: str) -> str:
    return urldefrag(url)[0].rstrip("/")


def has_value(text: str, value: str) -> bool:
    """value occurs in text as a whole token (so id 12 doesn't match 123)."""
    return re.search(rf"(?<![0-9A-Za-z]){re.escape(value)}(?![0-9A-Za-z])", text) is not None


# --------------------------------------------------------------------------
# Recognising result objects in JSON
# --------------------------------------------------------------------------

NAME_KEYS = ("name", "title", "product_name", "productname", "display_name", "displayname")
DESC_KEYS = ("description", "short_description", "shortdescription", "summary", "overview", "synopsis")
IMAGE_KEYS = ("image", "images", "image_url", "imageurl", "thumbnail", "thumbnail_url", "thumb",
              "img", "picture", "photo", "featured_image", "featuredimage", "poster", "poster_path", "cover")
PRICE_KEYS = ("price", "prices", "sale_price", "saleprice", "regular_price", "price_range",
              "pricerange", "final_price", "offers")
YEAR_KEYS = ("year", "release_date", "releasedate", "date_published", "datepublished", "first_air_date")
URL_KEYS = ("url", "link", "permalink", "href", "product_url", "producturl", "canonical_url", "canonicalurl")
ID_KEYS = ("id", "sku", "product_id", "productid", "item_id", "itemid", "slug", "handle", "asin", "uuid")


def _lower(node: dict) -> dict:
    return {str(k).lower(): v for k, v in node.items()}


def _filled(low: dict, keys) -> bool:
    return any(low.get(k) not in (None, "", [], {}) for k in keys)


def make_item(node, base_url: str, source: str, source_url: Optional[str] = None,
              title: Optional[str] = None, url: Optional[str] = None) -> dict:
    """Wrap a raw result. title/ids/url are only derived to identify and open it."""
    low = _lower(node) if isinstance(node, dict) else {}
    if title is None:
        title = next((low[k] for k in NAME_KEYS if isinstance(low.get(k), str) and low[k].strip()), None)
    ids = {k: str(low[k]) for k in ID_KEYS
           if isinstance(low.get(k), (str, int)) and not isinstance(low.get(k), bool) and str(low[k]).strip()}
    if url is None:
        url = next((low[k] for k in URL_KEYS if isinstance(low.get(k), str) and low[k].strip()), None)
    return {
        "title": title.strip() if isinstance(title, str) else None,
        "ids": ids,
        "url": urljoin(base_url, url) if url else None,
        "source": source,
        "source_url": source_url,
        "result": node,
        "detail": None,
    }


def find_items(node, base_url: str, source: str, source_url: Optional[str] = None,
               depth: int = 0, out: Optional[list] = None) -> list:
    """Objects that look like a result: a name plus an image, price, description or date."""
    if out is None:
        out = []
    if depth > 10 or len(out) >= 500:
        return out
    if isinstance(node, dict):
        low = _lower(node)
        has_name = any(isinstance(low.get(k), str) and low[k].strip() for k in NAME_KEYS)
        if has_name and (_filled(low, IMAGE_KEYS) or _filled(low, PRICE_KEYS)
                         or _filled(low, DESC_KEYS) or _filled(low, YEAR_KEYS)):
            out.append(make_item(node, base_url, source, source_url))
        else:
            for v in node.values():
                find_items(v, base_url, source, source_url, depth + 1, out)
    elif isinstance(node, list):
        for v in node:
            find_items(v, base_url, source, source_url, depth + 1, out)
    return out


def item_key(item: dict) -> str:
    for k in ID_KEYS:
        if item["ids"].get(k):
            return f"{k}:{item['ids'][k]}"
    if item.get("url"):
        return normalize_url(item["url"])
    return f"title:{(item.get('title') or '').lower()}"


def same_item(candidate: dict, item: dict) -> bool:
    shared = set(candidate["ids"]) & set(item["ids"])
    if shared:
        return any(candidate["ids"][k] == item["ids"][k] for k in shared)
    if candidate.get("url") and item.get("url"):
        return normalize_url(candidate["url"]) == normalize_url(item["url"])
    return bool(item.get("title")) and (candidate.get("title") or "").lower() == item["title"].lower()


def dedupe(items: list) -> list:
    seen, out = set(), []
    for i in items:
        k = item_key(i)
        if k not in seen:
            seen.add(k)
            out.append(i)
    return out


def relevant_json(captured: list, item: dict) -> list:
    """Responses that belong to this item: its id is in the request URL, or it contains the item."""
    ids = [v for v in item["ids"].values() if len(v) >= 3]   # tiny ids match everything
    out = []
    for url, data in list(captured):
        if any(has_value(url, v) for v in ids):
            out.append({"url": url, "data": data})
            continue
        match = next((c for c in find_items(data, url, "json", url) if same_item(c, item)), None)
        if match:
            out.append({"url": url, "data": match["result"]})
    return out


# --------------------------------------------------------------------------
# JSON-LD and embedded JSON scripts
# --------------------------------------------------------------------------

ITEM_TYPES = {"Product", "ProductGroup", "IndividualProduct", "Movie", "TVMovie", "TVSeries",
              "Book", "VideoObject", "CreativeWork", "Event", "Recipe", "Course"}


async def read_jsonld(page) -> list:
    blocks = []
    for raw in await page.locator('script[type="application/ld+json"]').all_text_contents():
        try:
            blocks.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return blocks


def iter_jsonld_items(node):
    if isinstance(node, list):
        for n in node:
            yield from iter_jsonld_items(n)
    elif isinstance(node, dict):
        t = node.get("@type")
        types = set(t if isinstance(t, list) else [t])
        if "ItemList" in types:
            for el in node.get("itemListElement") or []:
                inner = el.get("item", el) if isinstance(el, dict) else None
                if isinstance(inner, dict) and (inner.get("name") or inner.get("url")):
                    yield inner
        elif types & ITEM_TYPES:
            yield node
        else:
            for key in ("@graph", "mainEntity", "itemListElement"):
                if key in node:
                    yield from iter_jsonld_items(node[key])


EMBEDDED_JS = """() => [...document.querySelectorAll(
    'script[type="application/json"], script#__NEXT_DATA__, script#__NUXT_DATA__')]
    .map((s, i) => [s.id || ('script-' + i), s.textContent])"""


async def read_embedded(page) -> dict:
    """{script id: text} of JSON data scripts (Next.js, Nuxt, Shopify, ...)."""
    try:
        pairs = await page.evaluate(EMBEDDED_JS)
    except Exception:
        return {}
    return {k: v for k, v in pairs if v and len(v) < MAX_JSON_BYTES * 5}


def parse_embedded(texts: dict) -> list:
    out = []
    for key, text in texts.items():
        try:
            out.append((key, json.loads(text)))
        except json.JSONDecodeError:
            continue
    return out


# --------------------------------------------------------------------------
# Meta tags, product options, variant attributes, visible text
# --------------------------------------------------------------------------

META_JS = """() => {
  const meta = {};
  for (const e of document.querySelectorAll('meta[property], meta[name], meta[itemprop]')) {
    const k = e.getAttribute('property') || e.getAttribute('name') || e.getAttribute('itemprop');
    const v = e.getAttribute('content');
    if (k && v && /^(og:|twitter:|product:|description$|keywords$|price|availability)/i.test(k)) meta[k] = v;
  }
  const canonical = document.querySelector('link[rel="canonical"]');
  if (canonical) meta['canonical'] = canonical.href;
  return meta;
}"""

# Product options shown on the page (color swatches, size/storage dropdowns, radio groups).
OPTIONS_JS = r"""() => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const labelFor = el => {
    const byFor = el.id && document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
    return clean((byFor && byFor.textContent) || (el.closest('label') && el.closest('label').textContent)
                 || el.getAttribute('aria-label') || el.getAttribute('title') || el.value);
  };
  const outside = el => el.closest('header, footer, nav, [role="navigation"], [role="dialog"]');
  const groupLabel = el => {
    const fs = el.closest('fieldset');
    const legend = fs && fs.querySelector('legend');
    const byFor = el.id && document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
    return clean((legend && legend.textContent) || (byFor && byFor.textContent) || el.getAttribute('aria-label')
                 || el.getAttribute('data-attribute_name') || el.name);
  };
  const groups = [];
  for (const sel of document.querySelectorAll('select')) {
    if (outside(sel) || /qty|quantity|currency|language|country|sort|per.?page/i.test(sel.name + sel.id)) continue;
    const options = [...sel.options].filter(o => o.value !== '')
      .map(o => ({ value: o.value, label: clean(o.textContent), disabled: o.disabled, selected: o.selected }));
    if (options.length) groups.push({ type: 'select', name: sel.name || sel.id || null, label: groupLabel(sel), options });
  }
  const radios = {};
  for (const r of document.querySelectorAll('input[type="radio"]')) {
    if (outside(r) || !r.name || /rating|review|shipping|payment/i.test(r.name)) continue;
    (radios[r.name] = radios[r.name] || []).push(r);
  }
  for (const [name, list] of Object.entries(radios)) {
    groups.push({ type: 'radio', name, label: groupLabel(list[0]),
                  options: list.map(r => ({ value: r.value, label: labelFor(r), disabled: r.disabled, selected: r.checked })) });
  }
  for (const g of document.querySelectorAll('[role="radiogroup"]')) {
    if (outside(g) || g.querySelector('input[type="radio"]')) continue;
    const options = [...g.querySelectorAll('[role="radio"]')].map(b => ({
      value: b.getAttribute('data-value') || b.getAttribute('aria-label') || clean(b.textContent),
      label: clean(b.getAttribute('aria-label') || b.textContent),
      disabled: b.getAttribute('aria-disabled') === 'true', selected: b.getAttribute('aria-checked') === 'true' }));
    if (options.length) groups.push({ type: 'swatch', name: null, label: clean(g.getAttribute('aria-label')), options });
  }
  return groups;
}"""

# Variant data some shops keep in HTML attributes, e.g. every color/size combination with
# its price and stock: <form data-product_variations="[...]"> (WooCommerce and other themes).
VARIANT_ATTRS_JS = r"""() => {
  const out = [];
  for (const el of document.querySelectorAll('form, [data-product_variations], [data-variants], [data-product]')) {
    for (const a of el.attributes) {
      if (!a.name.startsWith('data-') || !/variation|variant|product|option|swatch|sku/i.test(a.name)) continue;
      const v = a.value.trim();
      if (v.length > 20 && (v[0] === '[' || v[0] === '{')) out.push([a.name, v]);
    }
  }
  return out;
}"""

TEXT_JS = """() => {
  const el = document.querySelector('main, [role="main"], article') || document.body;
  return (el.innerText || '').replace(/\\n{3,}/g, '\\n\\n').trim();
}"""


async def collect_detail(page, captured: list, item: Optional[dict]) -> dict:
    """Everything one page holds. item=None (crawl mode): keep all responses/scripts unfiltered."""
    embedded = []
    for key, data in parse_embedded(await read_embedded(page)):
        if item is None:
            embedded.append({"script": key, "data": data})
            continue
        match = next((c for c in find_items(data, page.url, "embedded_json") if same_item(c, item)), None)
        if match:
            embedded.append({"script": key, "data": match["result"]})
    text = await page.evaluate(TEXT_JS)
    variants = []
    for attribute, raw in await page.evaluate(VARIANT_ATTRS_JS):
        try:
            variants.append({"attribute": attribute, "data": json.loads(raw)})
        except json.JSONDecodeError:
            continue
    return {
        "url": page.url,
        "title": await page.title(),
        "json": relevant_json(captured, item) if item else [{"url": u, "data": d} for u, d in captured],
        "embedded": embedded,
        "jsonld": await read_jsonld(page),
        "meta": await page.evaluate(META_JS),
        "variants": variants,
        "options": await page.evaluate(OPTIONS_JS),
        "text": text[:MAX_TEXT_CHARS],
    }


# --------------------------------------------------------------------------
# Rendered result grid (search pages without usable JSON)
# --------------------------------------------------------------------------

DOM_GRID_JS = r"""
() => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  // Climb to the largest ancestor that is still one item: stop once the parent holds
  // several images/headings (it is the grid), or several links in a text-only list.
  const HEADS = 'h1,h2,h3,h4,h5,h6';
  const cardOf = start => {
    let card = start;
    while (card.parentElement && card.parentElement !== document.body) {
      const p = card.parentElement;
      const imgs = p.querySelectorAll('img').length, heads = p.querySelectorAll(HEADS).length;
      const hrefs = new Set([...p.querySelectorAll('a[href]')].map(x => x.href)).size;
      if (imgs > 1 || heads > 1 || (hrefs > 1 && imgs === 0 && heads === 0)) break;
      card = p;
    }
    return card;
  };
  // Group key: repeated cards have the same tag and sit in the same kind of container.
  // (Card classes themselves vary per item: "first", "instock", category names, ...)
  const sig = el => {
    const parts = [el.tagName];
    for (let n = el.parentElement, i = 0; n && n !== document.body && i < 2; n = n.parentElement, i++) {
      const cls = [...n.classList].filter(c => !/\d/.test(c)).sort().join('.');
      parts.push(n.tagName + (cls ? '.' + cls : ''));
    }
    return parts.join('<');
  };
  const imgSrc = img => {
    if (!img) return null;
    const srcset = img.getAttribute('srcset') || img.getAttribute('data-srcset');
    return img.getAttribute('data-src') || img.getAttribute('data-lazy-src') ||
           img.getAttribute('data-original') || img.getAttribute('src') ||
           (srcset ? srcset.split(',')[0].trim().split(' ')[0] : null);
  };
  const HEADING = 'h1,h2,h3,h4,h5,h6,[class*="title" i],[class*="name" i]';
  const groups = new Map();
  const seen = new Set();
  for (const a of document.querySelectorAll('a[href], img')) {
    if (a.closest('nav, header, footer, [role="navigation"]')) continue;
    const card = cardOf(a);
    if (seen.has(card)) continue;
    if (!card.querySelector('img, picture, [style*="background-image"]') && !card.querySelector(HEADING)) continue;
    seen.add(card);
    const key = sig(card);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(card);
  }
  const out = [];
  // A grid repeats; singletons are usually page chrome. Only when no repeated group exists
  // (a search with one result) does a lone card count, and only a complete one.
  const hasGrid = [...groups.values()].some(cards => cards.length >= 2);
  const complete = card => card.querySelector('img') && card.querySelector(HEADING) &&
                           (card.matches('a[href]') || card.querySelector('a[href]'));
  for (const cards of groups.values()) {
    if (hasGrid ? cards.length < 2 : !complete(cards[0])) continue;
    for (const card of cards) {
      const img = card.querySelector('img');
      const heading = card.querySelector(HEADING);
      const link = card.matches('a[href]') ? card : (card.querySelector('a[href]') || card.closest('a[href]'));
      const title = clean(heading && heading.textContent) || clean(img && img.getAttribute('alt')) ||
                    clean(link && link.getAttribute('title')) || clean(link && link.getAttribute('aria-label')) ||
                    clean(link && link.textContent).slice(0, 200);
      if (!title) continue;
      let image = imgSrc(img);
      if (!image) {
        const bg = card.matches('[style*="background-image"]') ? card : card.querySelector('[style*="background-image"]');
        const m = bg && bg.style.backgroundImage.match(/url\(["']?(.*?)["']?\)/);
        image = m ? m[1] : null;
      }
      const text = (card.innerText || card.textContent || '').replace(/\s*\n\s*/g, '\n').trim().slice(0, 500);
      out.push({ title, image: image ? new URL(image, location.href).href : null,
                 href: link ? link.href : null, text });
    }
  }
  return out;
}
"""


async def extract_dom_grid(page, page_url: str) -> list:
    """Result cards from the rendered page. Each raw result is {title, image, href, text}."""
    rows = await page.evaluate(DOM_GRID_JS)
    page_key = normalize_url(page_url)
    out, seen = [], set()
    for r in rows:
        url = urldefrag(r["href"])[0] if r.get("href") else None   # JS-click cards have no href
        dedup = normalize_url(url) if url else r["title"].lower()
        if dedup == page_key or dedup in seen:
            continue
        seen.add(dedup)
        out.append(make_item(r, page_url, "dom", title=r["title"], url=url))
    return out
