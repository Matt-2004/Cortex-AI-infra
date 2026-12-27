"""Unit tests for network filtering, JSON/XML/RSC/structured/HTML parsing, and normalization."""

from __future__ import annotations

import json

from web_crawl.html_parser import parse_html_content
from web_crawl.json_parser import parse_api_response, parse_json_safely
from web_crawl.network_filter import FilteredResponse, process_network_events, scrub_sensitive_data
from web_crawl.normalizer import deduplicate_and_merge_entities, normalize_price
from web_crawl.rsc_parser import is_rsc_payload, parse_rsc_payload
from web_crawl.structured_data_parser import parse_structured_data


def test_network_filter_separates_events_filters_assets_and_scrubs_secrets() -> None:
    events = [
        {"event_type": "request", "url": "https://site.com/_next/static/app.js", "method": "GET", "resource_type": "script"},
        {"event_type": "response", "url": "https://site.com/_next/static/app.js", "status": 200, "headers": {"content-type": "application/javascript"}, "body": {"text": "console.log(1)"}},
        {"event_type": "request", "url": "https://www.google-analytics.com/g/collect", "method": "POST", "resource_type": "fetch"},
        {"event_type": "response", "url": "https://www.google-analytics.com/g/collect", "status": 200, "headers": {"content-type": "application/json"}, "body": {"text": '{"ok":true}'}},
        {"event_type": "request", "url": "https://site.com/api/auth/me", "method": "GET", "resource_type": "fetch"},
        {"event_type": "response", "url": "https://site.com/api/auth/me", "status": 401, "headers": {"content-type": "application/json", "set-cookie": "sid=secret"}, "body": {"text": '{"message":"Not authenticated"}'}},
        {"event_type": "request", "url": "https://site.com/api/courses", "method": "GET", "resource_type": "fetch"},
        {
            "event_type": "response",
            "url": "https://site.com/api/courses",
            "status": 200,
            "headers": {"content-type": "application/json; charset=utf-8", "authorization": "Bearer topsecret1234567890"},
            "body": {"text": json.dumps({"courses": [{"id": "c1", "title": "Python 101", "price": 49, "access_token": "tok_secret"}]})},
        },
        {"event_type": "request_failed", "url": "https://site.com/api/reviews", "method": "GET", "resource_type": "fetch", "failure_text": "net::ERR_TIMED_OUT"},
    ]

    summary = process_network_events(events, page_url="https://site.com/courses")
    assert summary.request_count == 4
    assert summary.response_count == 4
    assert len(summary.failed_requests) == 1
    assert len(summary.auth_endpoint_statuses) == 1
    assert len(summary.filtered_responses) == 1
    api_resp = summary.filtered_responses[0]
    assert api_resp.url == "https://site.com/api/courses"
    assert api_resp.resource_type == "fetch"
    assert api_resp.detected_format == "json"
    assert "authorization" not in api_resp.headers
    assert "set-cookie" not in api_resp.headers


def test_scrub_sensitive_data_removes_tokens_cookies_and_jwts() -> None:
    sample = {
        "title": "Course A",
        "password": "hunter2",
        "api_key": "sk-12345",
        "cookie": "session=abc",
        "note": "Authorization header was Bearer abcdef1234567890 and jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature12345",
    }
    scrubbed = scrub_sensitive_data(sample)
    assert "password" not in scrubbed
    assert "api_key" not in scrubbed
    assert "cookie" not in scrubbed
    assert "abcdef1234567890" not in scrubbed["note"]
    assert "eyJhbGciOiJIUzI1NiJ9" not in scrubbed["note"]
    assert scrubbed["title"] == "Course A"


def test_json_parser_handles_xssi_malformed_and_nested_entities() -> None:
    payload, err = parse_json_safely(")]}',\n{\"items\": [{\"id\": 1, \"title\": \"Desk Lamp\", \"price\": 39.5, \"category\": \"Lighting\"}]}")
    assert err is None
    assert payload["items"][0]["title"] == "Desk Lamp"

    bad_payload, bad_err = parse_json_safely('{"courses": [{"title": "Truncated"')
    assert bad_payload is None
    assert bad_err is not None

    resp = FilteredResponse(
        url="https://shop.example.com/api/products",
        status=200,
        method="GET",
        resource_type="fetch",
        content_type="application/json",
        detected_format="json",
        body_text=json.dumps({
            "data": {
                "products": [
                    {
                        "_id": "p1",
                        "name": "Kettlebell 16kg",
                        "description": "Cast iron kettlebell with powder coat finish.",
                        "price": 65,
                        "currency": "USD",
                        "category": "Equipment",
                        "brand": {"id": "b1", "name": "IronWorks"},
                        "image": "/img/kb16.jpg",
                        "secret_token": "should-never-leak",
                    }
                ]
            }
        }),
    )
    parsed = parse_api_response(resp)
    assert parsed.is_business_data is True
    assert len(parsed.entities) == 1
    ent = parsed.entities[0]
    assert ent["name"] == "Kettlebell 16kg"
    assert ent["entity_type"] == "product"
    assert ent["provider"] == "IronWorks"
    assert "secret_token" not in json.dumps(parsed.summary)


def test_rsc_parser_filters_imports_handles_invalid_lines_and_extracts_props() -> None:
    rsc_body = "\n".join([
        '2:I[9107,[],"ClientPageRoot"]',
        '3:I[3690,["chunks/page.js"],"default",1]',
        '4:T1b,Welcome to the Data Catalog',
        '5:NOT_VALID_JSON_LINE',
        '0:["$","$L2",null,{"initialCourses":[{"id":"10","title":"Mobility Mastery","description":"Full body joint mobility program.","price":49,"category":"Mobility"}],"children":["$","$L3",null,{}]}]',
        'c:[["$","title","0",{"children":"Courses Catalog"}],["$","meta","1",{"name":"description","content":"Learn mobility online."}]]',
    ])
    assert is_rsc_payload("text/x-component", rsc_body) is True

    parsed = parse_rsc_payload(rsc_body, source_url="https://site.com/courses?_rsc=xyz")
    assert parsed.module_imports_filtered == 2
    assert parsed.unparseable_lines == 1
    assert parsed.decoding_incomplete is True
    assert "$L2" in parsed.unresolved_references
    assert parsed.metadata.get("title") == "Courses Catalog"
    assert parsed.metadata.get("description") == "Learn mobility online."
    assert len(parsed.entities) == 1
    assert parsed.entities[0]["name"] == "Mobility Mastery"


def test_structured_data_parser_extracts_jsonld_and_handles_malformed_block() -> None:
    html = """
    <html lang="en">
      <head>
        <title>Academy</title>
        <meta name="description" content="Online engineering academy." />
        <script type="application/ld+json">{bad json</script>
        <script type="application/ld+json">
          {
            "@context": "https://schema.org",
            "@type": "Course",
            "name": "Distributed Systems",
            "description": "Deep dive into consensus, replication, and fault tolerance.",
            "provider": {"@type": "Organization", "name": "SysLab"},
            "offers": {"@type": "Offer", "price": "129.00", "priceCurrency": "USD"}
          }
        </script>
      </head>
      <body><main><h1>Academy</h1></main></body>
    </html>
    """
    res = parse_structured_data(html, source_url="https://academy.example.com/courses")
    assert res.metadata["title"] == "Academy"
    assert len(res.warnings) == 1
    assert len(res.entities) == 1
    assert res.entities[0]["name"] == "Distributed Systems"
    assert res.entities[0]["entity_type"] == "course"
    assert res.entities[0]["price"] == "129.00"
    assert res.entities[0]["currency"] == "USD"


def test_html_parser_strips_chrome_and_extracts_repeating_cards() -> None:
    html = """
    <html>
      <head><title>Store</title></head>
      <body>
        <header><nav><a href="/">Home</a><a href="/login">Login</a><a href="/courses">Courses</a></nav></header>
        <div class="cookie-banner">We use cookies to track you.</div>
        <main>
          <h1>Featured Courses</h1>
          <div class="grid">
            <article>
              <img src="/img/a.jpg" alt="A" />
              <h3>Strength Basics</h3>
              <p>A practical four-week strength training guide for busy professionals.</p>
              <span>$49</span>
              <span>Beginner</span>
              <a href="/courses/strength-basics">View Course</a>
            </article>
            <article>
              <img src="/img/b.jpg" alt="B" />
              <h3>Core Stability</h3>
              <p>Build rotational core strength and spinal endurance with minimal equipment.</p>
              <span>Free</span>
              <span>All Levels</span>
              <a href="/courses/core-stability">View Course</a>
            </article>
          </div>
        </main>
        <footer><p>Copyright 2026 Example Corp</p><a href="/privacy">Privacy</a></footer>
      </body>
    </html>
    """
    parsed = parse_html_content(html, base_url="https://example.com/courses")
    assert "We use cookies" not in parsed.main_text
    assert "Copyright 2026" not in parsed.main_text
    assert len(parsed.entities) == 2
    assert parsed.entities[0]["name"] == "Strength Basics"
    assert parsed.entities[0]["price"] == "$49"
    assert parsed.entities[1]["name"] == "Core Stability"
    assert parsed.entities[1]["price"] == "Free"
    link_urls = [l["url"] for l in parsed.relevant_internal_links]
    assert "https://example.com/login" not in link_urls
    assert "https://example.com/privacy" not in link_urls
    assert "https://example.com/courses/strength-basics" in link_urls


def test_normalizer_price_parsing_and_cross_source_merging() -> None:
    assert normalize_price("$79.50") == {"amount": 79.5, "currency": "USD", "is_free": False, "raw": "$79.50"}
    assert normalize_price("Free") == {"amount": 0.0, "currency": None, "is_free": True, "raw": "Free"}
    assert normalize_price(59) == {"amount": 59.0, "currency": None, "is_free": False, "raw": "59"}

    merged = deduplicate_and_merge_entities(
        [
            {
                "entity_type": "course",
                "id": "c1",
                "name": "Morning Yoga Flow",
                "price": 59,
                "category": "Yoga",
                "provider": "Priya Anand",
                "extraction_source": "json_api",
                "source_url": "https://site.com/api/courses",
            },
            {
                "entity_type": "course",
                "name": "Morning   Yoga Flow",
                "price": "$59",
                "url": "/courses/c1",
                "categories": ["Yoga", "Priya Anand"],
                "extraction_source": "html_cards",
                "source_url": "https://site.com/courses",
            },
        ],
        base_url="https://site.com/courses",
    )
    assert len(merged) == 1
    ent = merged[0]
    assert ent["price"]["amount"] == 59.0
    assert ent["price"]["currency"] == "USD"
    assert ent["url"] == "https://site.com/courses/c1"
    assert "categories" not in ent  # Provider name stripped, collapsed to single category
    assert ent["category"] == "Yoga"
    assert ent["extraction_sources"] == ["json_api", "html_cards"]
