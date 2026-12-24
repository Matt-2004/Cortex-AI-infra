"""Controlled multi-domain website fixtures with ground truth for unit tests, integration tests,
and quantitative evaluation (recall, precision, F1, attribute accuracy, NDCG@K, incremental refresh).

All fixtures run in-process via `httpx.MockTransport` injected into `HttpFallbackCrawler`,
requiring zero live internet access or external browser processes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class MockPageSpec:
    url: str
    html: str
    status_code: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    redirect_to: str | None = None


@dataclass
class GroundTruthEntity:
    name: str
    entity_type: str
    price: float | None = None
    currency: str | None = None
    category: str | None = None


@dataclass
class WebsiteFixture:
    name: str
    domain_kind: str
    root_url: str
    pages: dict[str, MockPageSpec]
    sitemap_xml: str | None = None
    robots_txt: str | None = None
    expected_relevant_urls: set[str] = field(default_factory=set)
    expected_trap_urls: set[str] = field(default_factory=set)
    expected_page_labels: dict[str, set[str]] = field(default_factory=dict)
    expected_entities: list[GroundTruthEntity] = field(default_factory=list)
    expected_policy_urls: set[str] = field(default_factory=set)
    recommendation_queries: list[tuple[str, set[str]]] = field(default_factory=list)
    policy_queries: list[tuple[str, set[str], list[str]]] = field(default_factory=list)

    def build_transport(self) -> httpx.MockTransport:
        """Build an `httpx.MockTransport` serving this fixture with ETag/304 & redirect support."""
        pages = self.pages
        sitemap_xml = self.sitemap_xml
        robots_txt = self.robots_txt
        base_origin = self.root_url.rstrip("/")

        def _handler(request: httpx.Request) -> httpx.Response:
            url_str = str(request.url)
            normalized = url_str.rstrip("/") if url_str != f"{base_origin}/" else url_str

            if sitemap_xml and url_str in (f"{base_origin}/sitemap.xml", f"{base_origin}/sitemap.xml/"):
                return httpx.Response(
                    200,
                    content=sitemap_xml.encode("utf-8"),
                    headers={"content-type": "application/xml"},
                    request=request,
                )

            if robots_txt and url_str in (f"{base_origin}/robots.txt", f"{base_origin}/robots.txt/"):
                return httpx.Response(
                    200,
                    content=robots_txt.encode("utf-8"),
                    headers={"content-type": "text/plain"},
                    request=request,
                )

            spec = pages.get(url_str) or pages.get(normalized) or pages.get(f"{normalized}/")
            if spec is None:
                return httpx.Response(
                    404,
                    content=b"<html><head><title>404 Not Found</title></head><body><h1>Not Found</h1></body></html>",
                    headers={"content-type": "text/html; charset=utf-8"},
                    request=request,
                )

            if spec.redirect_to:
                return httpx.Response(
                    spec.status_code if spec.status_code in (301, 302, 303, 307, 308) else 302,
                    headers={"location": spec.redirect_to, **spec.headers},
                    request=request,
                )

            req_inm = request.headers.get("if-none-match")
            spec_etag = spec.headers.get("etag") or spec.headers.get("ETag")
            if req_inm and spec_etag and req_inm == spec_etag and spec.status_code == 200:
                return httpx.Response(304, headers={"etag": spec_etag}, request=request)

            headers = {"content-type": "text/html; charset=utf-8", **spec.headers}
            return httpx.Response(
                spec.status_code,
                content=spec.html.encode("utf-8"),
                headers=headers,
                request=request,
            )

        return httpx.MockTransport(_handler)


def _html_doc(
    *,
    title: str,
    body: str,
    lang: str = "en",
    nav_links: list[tuple[str, str]] | None = None,
    footer_links: list[tuple[str, str]] | None = None,
    json_ld: Any | None = None,
    extra_head: str = "",
    canonical: str | None = None,
) -> str:
    nav_html = ""
    if nav_links:
        items = " ".join(f'<a href="{href}">{label}</a>' for href, label in nav_links)
        nav_html = f"<header><nav>{items}</nav></header>"
    footer_html = ""
    if footer_links:
        items = " ".join(f'<a href="{href}">{label}</a>' for href, label in footer_links)
        footer_html = f"<footer>{items}</footer>"
    ld_html = ""
    if json_ld is not None:
        ld_html = f'<script type="application/ld+json">{json.dumps(json_ld)}</script>'
    canon_html = f'<link rel="canonical" href="{canonical}">' if canonical else ""
    return (
        f'<!DOCTYPE html><html lang="{lang}"><head><meta charset="utf-8">'
        f"<title>{title}</title>{canon_html}{ld_html}{extra_head}</head>"
        f"<body>{nav_html}<main>{body}</main>{footer_html}</body></html>"
    )


def _add_entity_detail_pages(
    pages: dict[str, MockPageSpec],
    items: list[dict[str, Any]],
    *,
    nav_links: list[tuple[str, str]],
) -> None:
    """Create realistic detail pages for JSON-LD/catalog items that declare a detail URL."""
    for item in items:
        url = item.get("url")
        if not url or url in pages:
            continue
        name = item.get("name", "Item")
        desc = item.get("description", "")
        pages[url] = MockPageSpec(
            url=url,
            html=_html_doc(
                title=name,
                nav_links=nav_links,
                canonical=url,
                json_ld=item if "@type" in item else None,
                body=f"<h1>{name}</h1><p>{desc}</p>",
            ),
        )


# ── 1. E-Commerce Fixture (Products + Detail Merge + Policies + Traps) ──────

def build_ecommerce_fixture() -> WebsiteFixture:
    root = "https://gearpeak.demo.test"
    nav = [
        ("/products", "Shop Products"),
        ("/policies/returns", "Return Policy"),
        ("/policies/shipping", "Shipping Policy"),
        ("/login", "Sign In"),
    ]
    footer = [
        ("/policies/returns", "Returns & Refunds"),
        ("/policies/shipping", "Shipping Information"),
        ("/calendar/2025/04/01", "Event Calendar"),
    ]

    p1_ld = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "TrailMax Running Shoes",
        "description": "Lightweight cushioned trail running shoes with Vibram grip for daily training.",
        "category": "Footwear",
        "url": f"{root}/products/trailmax-shoe",
        "offers": {"@type": "Offer", "price": "119.00", "priceCurrency": "USD", "availability": "https://schema.org/InStock"},
        "aggregateRating": {"@type": "AggregateRating", "ratingValue": "4.8", "reviewCount": "142"},
    }
    p2_ld = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "SummitPack 35L Hiking Backpack",
        "description": "Weatherproof 35L hiking backpack with ventilated suspension frame.",
        "category": "Backpacks",
        "url": f"{root}/products/summit-pack",
        "offers": {"@type": "Offer", "price": "149.00", "priceCurrency": "USD", "availability": "https://schema.org/InStock"},
        "aggregateRating": {"@type": "AggregateRating", "ratingValue": "4.7", "reviewCount": "89"},
    }
    p3_ld = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "AeroLite Waterproof Rain Jacket",
        "description": "Breathable 3-layer waterproof shell jacket designed for alpine trekking.",
        "category": "Apparel",
        "url": f"{root}/products/aerolite-jacket",
        "offers": {"@type": "Offer", "price": "185.00", "priceCurrency": "USD", "availability": "https://schema.org/InStock"},
        "aggregateRating": {"@type": "AggregateRating", "ratingValue": "4.6", "reviewCount": "64"},
    }

    pages = {
        f"{root}/": MockPageSpec(
            url=f"{root}/",
            headers={"etag": '"gp-home-v1"'},
            html=_html_doc(
                title="GearPeak Outdoor Equipment",
                nav_links=nav,
                footer_links=footer,
                canonical=f"{root}/",
                body=(
                    "<h1>GearPeak Outdoor Equipment</h1>"
                    "<p>Durable outdoor footwear, hiking packs, and waterproof shells engineered for mountain trails.</p>"
                    '<a href="/products">Browse All Products</a>'
                ),
            ),
        ),
        f"{root}/products": MockPageSpec(
            url=f"{root}/products",
            headers={"etag": '"gp-products-v1"'},
            html=_html_doc(
                title="Outdoor Products Catalog - GearPeak",
                nav_links=nav,
                footer_links=footer,
                canonical=f"{root}/products",
                json_ld=[p1_ld, p2_ld],
                body=(
                    "<h1>Outdoor Products Catalog</h1>"
                    '<article><h2><a href="/products/trailmax-shoe">TrailMax Running Shoes</a></h2><p>$119.00</p></article>'
                    '<article><h2><a href="/products/summit-pack">SummitPack 35L Hiking Backpack</a></h2><p>$149.00</p></article>'
                    '<a rel="next" href="/products?page=2">Next</a>'
                    '<a href="/products?page=50">Page 50</a>'
                ),
            ),
        ),
        f"{root}/products?page=2": MockPageSpec(
            url=f"{root}/products?page=2",
            headers={"etag": '"gp-products-p2-v1"'},
            html=_html_doc(
                title="Outdoor Products Catalog Page 2 - GearPeak",
                nav_links=nav,
                footer_links=footer,
                canonical=f"{root}/products?page=2",
                json_ld=[p3_ld],
                body=(
                    "<h1>Outdoor Products Catalog - Page 2</h1>"
                    '<article><h2><a href="/products/aerolite-jacket">AeroLite Waterproof Rain Jacket</a></h2><p>$185.00</p></article>'
                ),
            ),
        ),
        f"{root}/products/trailmax-shoe": MockPageSpec(
            url=f"{root}/products/trailmax-shoe",
            headers={"etag": '"gp-trailmax-v1"'},
            html=_html_doc(
                title="TrailMax Running Shoes - GearPeak",
                nav_links=nav,
                footer_links=footer,
                canonical=f"{root}/products/trailmax-shoe",
                json_ld={
                    **p1_ld,
                    "description": (
                        "Lightweight cushioned trail running shoes with Vibram Megagrip outsole, "
                        "6mm heel-to-toe drop, rock plate protection, and breathable ripstop mesh."
                    ),
                },
                body=(
                    "<h1>TrailMax Running Shoes</h1>"
                    "<p>Lightweight cushioned trail running shoes with Vibram Megagrip outsole and rock plate protection.</p>"
                ),
            ),
        ),
        f"{root}/products/summit-pack": MockPageSpec(
            url=f"{root}/products/summit-pack",
            headers={"etag": '"gp-summit-v1"'},
            html=_html_doc(
                title="SummitPack 35L Hiking Backpack - GearPeak",
                nav_links=nav,
                footer_links=footer,
                canonical=f"{root}/products/summit-pack",
                json_ld=p2_ld,
                body="<h1>SummitPack 35L Hiking Backpack</h1><p>Weatherproof 35L pack with hydration sleeve and rain cover.</p>",
            ),
        ),
        f"{root}/products/aerolite-jacket": MockPageSpec(
            url=f"{root}/products/aerolite-jacket",
            headers={"etag": '"gp-aerolite-v1"'},
            html=_html_doc(
                title="AeroLite Waterproof Rain Jacket - GearPeak",
                nav_links=nav,
                footer_links=footer,
                canonical=f"{root}/products/aerolite-jacket",
                json_ld=p3_ld,
                body="<h1>AeroLite Waterproof Rain Jacket</h1><p>20,000mm waterproof breathable alpine trekking jacket.</p>",
            ),
        ),
        f"{root}/policies/returns": MockPageSpec(
            url=f"{root}/policies/returns",
            headers={"etag": '"gp-returns-v1"'},
            html=_html_doc(
                title="Return and Refund Policy - GearPeak",
                nav_links=nav,
                footer_links=footer,
                canonical=f"{root}/policies/returns",
                body=(
                    "<h1>Return and Refund Policy</h1>"
                    "<p>Effective Date: January 15, 2026</p>"
                    "<h2>30-Day Return Eligibility</h2>"
                    "<p>Customers may return unworn items in original packaging within 30 days of delivery for a full refund to the original payment method.</p>"
                    "<h2>Non-Returnable Exceptions</h2>"
                    "<p>Final-sale clearance items and custom-fitted climbing harnesses are not eligible for returns unless defective on arrival.</p>"
                    "<h2>Refund Processing Timeline</h2>"
                    "<p>Approved refunds are processed within 5 business days after warehouse inspection. Return shipping is free for exchanges and $7.95 for standard refunds.</p>"
                ),
            ),
        ),
        f"{root}/policies/shipping": MockPageSpec(
            url=f"{root}/policies/shipping",
            headers={"etag": '"gp-shipping-v1"'},
            html=_html_doc(
                title="Shipping Policy - GearPeak",
                nav_links=nav,
                footer_links=footer,
                canonical=f"{root}/policies/shipping",
                body=(
                    "<h1>Shipping Policy</h1>"
                    "<p>Last Updated: February 1, 2026</p>"
                    "<h2>Standard and Express Delivery</h2>"
                    "<p>Orders over $75 qualify for free standard shipping (3 to 5 business days). Orders under $75 incur a flat $8.99 shipping fee.</p>"
                    "<p>Express 2-day air shipping is available for $19.99 on orders placed before 2:00 PM EST.</p>"
                ),
            ),
        ),
    }

    sitemap = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        f"<url><loc>{root}/products</loc></url>"
        f"<url><loc>{root}/policies/returns</loc></url>"
        f"<url><loc>{root}/policies/shipping</loc></url>"
        "</urlset>"
    )

    return WebsiteFixture(
        name="gearpeak_ecommerce",
        domain_kind="ecommerce",
        root_url=f"{root}/",
        pages=pages,
        sitemap_xml=sitemap,
        expected_relevant_urls={
            f"{root}/products",
            f"{root}/products?page=2",
            f"{root}/products/trailmax-shoe",
            f"{root}/products/summit-pack",
            f"{root}/products/aerolite-jacket",
            f"{root}/policies/returns",
            f"{root}/policies/shipping",
        },
        expected_trap_urls={f"{root}/login", f"{root}/calendar/2025/04/01", f"{root}/products?page=50"},
        expected_page_labels={
            f"{root}/products": {"entity_listing"},
            f"{root}/products/trailmax-shoe": {"entity_detail"},
            f"{root}/policies/returns": {"policy"},
            f"{root}/policies/shipping": {"policy"},
        },
        expected_entities=[
            GroundTruthEntity("TrailMax Running Shoes", "product", 119.0, "USD", "Footwear"),
            GroundTruthEntity("SummitPack 35L Hiking Backpack", "product", 149.0, "USD", "Backpacks"),
            GroundTruthEntity("AeroLite Waterproof Rain Jacket", "product", 185.0, "USD", "Apparel"),
        ],
        expected_policy_urls={f"{root}/policies/returns", f"{root}/policies/shipping"},
        recommendation_queries=[
            ("trail running shoes under $150", {"TrailMax Running Shoes"}),
            ("waterproof hiking backpack", {"SummitPack 35L Hiking Backpack"}),
            ("rain jacket for trekking", {"AeroLite Waterproof Rain Jacket"}),
        ],
        policy_queries=[
            ("How many days do I have to return an item for a refund?", {f"{root}/policies/returns"}, ["30 days", "5 business days"]),
            ("What order amount qualifies for free standard shipping?", {f"{root}/policies/shipping"}, ["$75", "3 to 5 business days"]),
        ],
    )


# ── 2. Educational Course Fixture (Courses + Mixed Pricing/FAQ Page) ────────

def build_courses_fixture() -> WebsiteFixture:
    root = "https://skillcraft.demo.test"
    nav = [
        ("/courses", "Courses"),
        ("/pricing-faq", "Pricing & FAQ"),
        ("/terms", "Terms & Refunds"),
    ]
    c1 = {
        "@context": "https://schema.org",
        "@type": "Course",
        "name": "Python for Data Engineering Bootcamp",
        "description": "10-week hands-on Python, SQL, and ETL pipeline engineering course for beginners.",
        "category": "Data Engineering",
        "url": f"{root}/courses/python-data-engineering",
        "offers": {"@type": "Offer", "price": "299", "priceCurrency": "USD"},
    }
    c2 = {
        "@context": "https://schema.org",
        "@type": "Course",
        "name": "Applied Machine Learning Systems",
        "description": "Production ML deployment, embeddings, vector search, and model evaluation.",
        "category": "Machine Learning",
        "url": f"{root}/courses/applied-ml-systems",
        "offers": {"@type": "Offer", "price": "399", "priceCurrency": "USD"},
    }
    pages = {
        f"{root}/": MockPageSpec(
            url=f"{root}/",
            headers={"etag": '"sc-home-v1"'},
            html=_html_doc(
                title="SkillCraft Academy - Online Tech Courses",
                nav_links=nav,
                canonical=f"{root}/",
                body="<h1>SkillCraft Academy</h1><p>Self-paced and cohort-based engineering courses with verified certificates.</p>",
            ),
        ),
        f"{root}/courses": MockPageSpec(
            url=f"{root}/courses",
            headers={"etag": '"sc-courses-v1"'},
            html=_html_doc(
                title="All Courses - SkillCraft Academy",
                nav_links=nav,
                canonical=f"{root}/courses",
                json_ld=[c1, c2],
                body="<h1>Course Catalog</h1><p>Explore practical courses in data engineering and machine learning.</p>",
            ),
        ),
        f"{root}/pricing-faq": MockPageSpec(
            url=f"{root}/pricing-faq",
            headers={"etag": '"sc-pricing-faq-v1"'},
            html=_html_doc(
                title="Course Pricing Plans and Frequently Asked Questions",
                nav_links=nav,
                canonical=f"{root}/pricing-faq",
                body=(
                    "<h1>Pricing Plans and Frequently Asked Questions</h1>"
                    "<h2>Subscription Plans</h2>"
                    "<table><thead><tr><th>Plan</th><th>Price</th><th>Description</th></tr></thead>"
                    "<tbody>"
                    "<tr><td>Starter Monthly Pass</td><td>$39/month</td><td>Access to all beginner courses and community forum.</td></tr>"
                    "<tr><td>Pro Annual Pass</td><td>$299/year</td><td>Full catalog access, live mentorship, and career certificates.</td></tr>"
                    "</tbody></table>"
                    "<h2>Frequently Asked Questions</h2>"
                    "<h3>Can I request a refund if a course is not right for me?</h3>"
                    "<p>Yes, all individual course purchases include a 14-day money-back guarantee if less than 25% of lessons are completed.</p>"
                    "<h3>Do I keep lifetime access to purchased courses?</h3>"
                    "<p>Individual course purchases include lifetime access to recordings and future syllabus updates.</p>"
                ),
            ),
        ),
        f"{root}/terms": MockPageSpec(
            url=f"{root}/terms",
            headers={"etag": '"sc-terms-v1"'},
            html=_html_doc(
                title="Terms of Service and Refund Policy - SkillCraft",
                nav_links=nav,
                canonical=f"{root}/terms",
                body=(
                    "<h1>Terms of Service and Refund Policy</h1>"
                    "<p>Effective Date: March 1, 2026</p>"
                    "<h2>Subscription Cancellation</h2>"
                    "<p>Monthly subscriptions may be cancelled at any time before the next billing date with zero penalty. Annual plans may be refunded within 14 days of purchase.</p>"
                ),
            ),
        ),
    }
    _add_entity_detail_pages(pages, [c1, c2], nav_links=nav)
    return WebsiteFixture(
        name="skillcraft_courses",
        domain_kind="education",
        root_url=f"{root}/",
        pages=pages,
        expected_relevant_urls={f"{root}/courses", f"{root}/pricing-faq", f"{root}/terms"},
        expected_page_labels={
            f"{root}/courses": {"entity_listing"},
            f"{root}/pricing-faq": {"pricing", "faq"},
            f"{root}/terms": {"policy"},
        },
        expected_entities=[
            GroundTruthEntity("Python for Data Engineering Bootcamp", "course", 299.0, "USD", "Data Engineering"),
            GroundTruthEntity("Applied Machine Learning Systems", "course", 399.0, "USD", "Machine Learning"),
            GroundTruthEntity("Starter Monthly Pass", "plan", 39.0, "USD"),
            GroundTruthEntity("Pro Annual Pass", "plan", 299.0, "USD"),
        ],
        expected_policy_urls={f"{root}/pricing-faq", f"{root}/terms"},
        recommendation_queries=[
            ("beginner python data engineering course", {"Python for Data Engineering Bootcamp"}),
            ("machine learning deployment course", {"Applied Machine Learning Systems"}),
        ],
        policy_queries=[
            ("What is the refund guarantee for course purchases?", {f"{root}/pricing-faq", f"{root}/terms"}, ["14-day", "25%"]),
        ],
    )


# ── 3. Fitness Studio Fixture (Table-based Memberships + Cancellation Policy)

def build_fitness_fixture() -> WebsiteFixture:
    root = "https://ironpulse.demo.test"
    nav = [
        ("/memberships", "Memberships & Pricing"),
        ("/classes", "Classes"),
        ("/cancellation-policy", "Cancellation Policy"),
    ]
    cls1 = {
        "@context": "https://schema.org",
        "@type": "Course",
        "name": "Beginner Strength Training Program",
        "description": "8-week guided barbell and kettlebell strength course for beginners.",
        "category": "Fitness",
        "url": f"{root}/classes/beginner-strength",
        "offers": {"@type": "Offer", "price": "1500", "priceCurrency": "THB"},
    }
    pages = {
        f"{root}/": MockPageSpec(
            url=f"{root}/",
            html=_html_doc(
                title="IronPulse Fitness Studio",
                nav_links=nav,
                canonical=f"{root}/",
                body="<h1>IronPulse Fitness Studio</h1><p>Strength training, mobility classes, and flexible gym memberships.</p>",
            ),
        ),
        f"{root}/memberships": MockPageSpec(
            url=f"{root}/memberships",
            html=_html_doc(
                title="Gym Memberships and Pricing - IronPulse",
                nav_links=nav,
                canonical=f"{root}/memberships",
                body=(
                    "<h1>Gym Memberships and Pricing</h1>"
                    "<table><thead><tr><th>Membership</th><th>Price</th><th>Description</th></tr></thead>"
                    "<tbody>"
                    "<tr><td>Off-Peak Gym Membership</td><td>$45/month</td><td>Full gym floor access Monday to Friday 6 AM to 4 PM.</td></tr>"
                    "<tr><td>All-Access Unlimited Membership</td><td>$89/month</td><td>Unlimited 24/7 gym access plus all group strength and HIIT classes.</td></tr>"
                    "</tbody></table>"
                ),
            ),
        ),
        f"{root}/classes": MockPageSpec(
            url=f"{root}/classes",
            html=_html_doc(
                title="Training Classes - IronPulse",
                nav_links=nav,
                canonical=f"{root}/classes",
                json_ld=[cls1],
                body="<h1>Strength and Conditioning Classes</h1><p>Small-group coached strength courses.</p>",
            ),
        ),
        f"{root}/cancellation-policy": MockPageSpec(
            url=f"{root}/cancellation-policy",
            html=_html_doc(
                title="Membership Cancellation Policy - IronPulse",
                nav_links=nav,
                canonical=f"{root}/cancellation-policy",
                body=(
                    "<h1>Membership Cancellation and Freeze Policy</h1>"
                    "<h2>Class Booking Cancellation</h2>"
                    "<p>Members must cancel reserved group classes at least 12 hours before start time to avoid a $10 late-cancel fee.</p>"
                    "<h2>Membership Termination</h2>"
                    "<p>Monthly memberships require 30 days written notice via email before the next billing cycle. Members may freeze their membership for up to 60 days per year at $15 per month.</p>"
                ),
            ),
        ),
    }
    _add_entity_detail_pages(pages, [cls1], nav_links=nav)
    return WebsiteFixture(
        name="ironpulse_fitness",
        domain_kind="fitness",
        root_url=f"{root}/",
        pages=pages,
        expected_relevant_urls={f"{root}/memberships", f"{root}/classes", f"{root}/cancellation-policy"},
        expected_page_labels={
            f"{root}/memberships": {"pricing"},
            f"{root}/classes": {"entity_listing"},
            f"{root}/cancellation-policy": {"policy"},
        },
        expected_entities=[
            GroundTruthEntity("Off-Peak Gym Membership", "membership", 45.0, "USD"),
            GroundTruthEntity("All-Access Unlimited Membership", "membership", 89.0, "USD"),
            GroundTruthEntity("Beginner Strength Training Program", "course", 1500.0, "THB", "Fitness"),
        ],
        expected_policy_urls={f"{root}/cancellation-policy"},
        recommendation_queries=[
            ("beginner strength training course", {"Beginner Strength Training Program"}),
            ("unlimited gym membership with group classes", {"All-Access Unlimited Membership"}),
        ],
        policy_queries=[
            ("How much notice is required to cancel a gym membership?", {f"{root}/cancellation-policy"}, ["30 days", "12 hours"]),
        ],
    )


# ── 4. Hotel Fixture (Rooms + Booking/Refund Policy + Contact) ──────────────

def build_hotel_fixture() -> WebsiteFixture:
    root = "https://azurebay.demo.test"
    nav = [
        ("/rooms", "Rooms & Suites"),
        ("/booking-policy", "Booking Policy"),
        ("/contact", "Contact & Hours"),
    ]
    r1 = {
        "@context": "https://schema.org",
        "@type": "HotelRoom",
        "name": "Ocean View Deluxe King Room",
        "description": "42 sqm balcony room overlooking Azure Bay with king bed and rainfall shower.",
        "category": "Rooms",
        "url": f"{root}/rooms/ocean-deluxe-king",
        "offers": {"@type": "Offer", "price": "220", "priceCurrency": "USD"},
    }
    r2 = {
        "@context": "https://schema.org",
        "@type": "HotelRoom",
        "name": "Garden Family Two-Bedroom Suite",
        "description": "78 sqm ground-floor family suite sleeping up to 4 guests with private terrace.",
        "category": "Suites",
        "url": f"{root}/rooms/garden-family-suite",
        "offers": {"@type": "Offer", "price": "340", "priceCurrency": "USD"},
    }
    pages = {
        f"{root}/": MockPageSpec(
            url=f"{root}/",
            html=_html_doc(
                title="Azure Bay Resort & Hotel",
                nav_links=nav,
                canonical=f"{root}/",
                body="<h1>Azure Bay Resort & Hotel</h1><p>Boutique beachfront rooms and family suites.</p>",
            ),
        ),
        f"{root}/rooms": MockPageSpec(
            url=f"{root}/rooms",
            html=_html_doc(
                title="Rooms and Suites - Azure Bay Resort",
                nav_links=nav,
                canonical=f"{root}/rooms",
                json_ld=[r1, r2],
                body="<h1>Rooms and Suites</h1><p>Book direct for complimentary breakfast.</p>",
            ),
        ),
        f"{root}/booking-policy": MockPageSpec(
            url=f"{root}/booking-policy",
            html=_html_doc(
                title="Booking, Check-In and Cancellation Policy - Azure Bay Resort",
                nav_links=nav,
                canonical=f"{root}/booking-policy",
                body=(
                    "<h1>Booking and Cancellation Policy</h1>"
                    "<h2>Check-In and Check-Out</h2>"
                    "<p>Check-in starts at 3:00 PM and check-out is at 11:00 AM. Late check-out until 2:00 PM is available for $40 subject to availability.</p>"
                    "<h2>Free Cancellation Window</h2>"
                    "<p>Standard reservations may be cancelled free of charge up to 48 hours prior to arrival. Cancellations within 48 hours are charged the first night rate.</p>"
                ),
            ),
        ),
        f"{root}/contact": MockPageSpec(
            url=f"{root}/contact",
            html=_html_doc(
                title="Contact Us and Reception Hours - Azure Bay Resort",
                nav_links=nav,
                canonical=f"{root}/contact",
                body=(
                    "<h1>Contact Azure Bay Resort</h1>"
                    "<h2>Front Desk Hours and Contact Details</h2>"
                    "<p>Reception is open 24 hours daily. Phone: +1-555-0192. Email: reservations@azurebay.demo.test. Address: 100 Coastal Road, Coral Harbor.</p>"
                ),
            ),
        ),
    }
    _add_entity_detail_pages(pages, [r1, r2], nav_links=nav)
    return WebsiteFixture(
        name="azurebay_hotel",
        domain_kind="hotel",
        root_url=f"{root}/",
        pages=pages,
        expected_relevant_urls={f"{root}/rooms", f"{root}/booking-policy", f"{root}/contact"},
        expected_page_labels={
            f"{root}/rooms": {"entity_listing"},
            f"{root}/booking-policy": {"policy"},
            f"{root}/contact": {"contact"},
        },
        expected_entities=[
            GroundTruthEntity("Ocean View Deluxe King Room", "hotelroom", 220.0, "USD", "Rooms"),
            GroundTruthEntity("Garden Family Two-Bedroom Suite", "hotelroom", 340.0, "USD", "Suites"),
        ],
        expected_policy_urls={f"{root}/booking-policy", f"{root}/contact"},
        recommendation_queries=[
            ("ocean view king room with balcony", {"Ocean View Deluxe King Room"}),
            ("two bedroom family suite for 4 guests", {"Garden Family Two-Bedroom Suite"}),
        ],
        policy_queries=[
            ("What time is check-in and when is cancellation free?", {f"{root}/booking-policy"}, ["3:00 PM", "48 hours"]),
        ],
    )


# ── 5. Services Fixture (Local Services + FAQ + Contact) ────────────────────

def build_services_fixture() -> WebsiteFixture:
    root = "https://brightclean.demo.test"
    nav = [
        ("/services", "Cleaning Services"),
        ("/faq", "FAQ"),
        ("/contact", "Contact"),
    ]
    s1 = {
        "@context": "https://schema.org",
        "@type": "Service",
        "name": "Deep Kitchen and Bath Sanitization",
        "description": "Thorough eco-friendly deep cleaning for kitchens, ovens, tiles, and bathrooms.",
        "category": "Home Cleaning",
        "url": f"{root}/services/deep-sanitization",
        "offers": {"@type": "Offer", "price": "160", "priceCurrency": "USD"},
    }
    s2 = {
        "@context": "https://schema.org",
        "@type": "Service",
        "name": "Move-Out Full Apartment Cleaning",
        "description": "Inspection-ready move-out cleaning covering baseboards, closets, windows, and floors.",
        "category": "Move-Out Cleaning",
        "url": f"{root}/services/move-out-cleaning",
        "offers": {"@type": "Offer", "price": "240", "priceCurrency": "USD"},
    }
    pages = {
        f"{root}/": MockPageSpec(
            url=f"{root}/",
            html=_html_doc(
                title="BrightClean Eco Home Services",
                nav_links=nav,
                canonical=f"{root}/",
                body="<h1>BrightClean Home Services</h1><p>Certified eco-friendly home and apartment cleaning teams.</p>",
            ),
        ),
        f"{root}/services": MockPageSpec(
            url=f"{root}/services",
            html=_html_doc(
                title="Home Cleaning Services - BrightClean",
                nav_links=nav,
                canonical=f"{root}/services",
                json_ld=[s1, s2],
                body="<h1>Our Cleaning Services</h1><p>Transparent flat-rate service packages.</p>",
            ),
        ),
        f"{root}/faq": MockPageSpec(
            url=f"{root}/faq",
            html=_html_doc(
                title="Frequently Asked Questions - BrightClean",
                nav_links=nav,
                canonical=f"{root}/faq",
                body=(
                    "<h1>Frequently Asked Questions</h1>"
                    "<h3>Do cleaners bring their own non-toxic supplies?</h3>"
                    "<p>Yes, every team arrives with plant-based cleaning solutions and HEPA vacuums at no extra cost.</p>"
                    "<h3>What is your satisfaction guarantee?</h3>"
                    "<p>If any area is missed, report it within 24 hours and we will send a team back for a free re-clean.</p>"
                ),
            ),
        ),
        f"{root}/contact": MockPageSpec(
            url=f"{root}/contact",
            html=_html_doc(
                title="Contact and Opening Hours - BrightClean",
                nav_links=nav,
                canonical=f"{root}/contact",
                body=(
                    "<h1>Contact BrightClean</h1>"
                    "<p>Opening Hours: Monday through Saturday, 8:00 AM to 6:00 PM. Call +1-555-0148 or email support@brightclean.demo.test.</p>"
                ),
            ),
        ),
    }
    _add_entity_detail_pages(pages, [s1, s2], nav_links=nav)
    return WebsiteFixture(
        name="brightclean_services",
        domain_kind="services",
        root_url=f"{root}/",
        pages=pages,
        expected_relevant_urls={f"{root}/services", f"{root}/faq", f"{root}/contact"},
        expected_page_labels={
            f"{root}/services": {"entity_listing"},
            f"{root}/faq": {"faq"},
            f"{root}/contact": {"contact"},
        },
        expected_entities=[
            GroundTruthEntity("Deep Kitchen and Bath Sanitization", "service", 160.0, "USD", "Home Cleaning"),
            GroundTruthEntity("Move-Out Full Apartment Cleaning", "service", 240.0, "USD", "Move-Out Cleaning"),
        ],
        expected_policy_urls={f"{root}/faq", f"{root}/contact"},
        recommendation_queries=[
            ("move-out apartment cleaning service", {"Move-Out Full Apartment Cleaning"}),
        ],
        policy_queries=[
            ("What happens if an area is missed during cleaning?", {f"{root}/faq"}, ["24 hours", "free re-clean"]),
        ],
    )


# ── 6. Policy-Heavy Website (Pure Policy/FAQ Knowledge Base, 0 Entities) ────

def build_policy_heavy_fixture() -> WebsiteFixture:
    root = "https://trustvault.demo.test"
    nav = [
        ("/privacy-policy", "Privacy Policy"),
        ("/terms-of-service", "Terms of Service"),
        ("/refund-policy", "Refund Policy"),
        ("/faq", "Help FAQ"),
    ]
    pages = {
        f"{root}/": MockPageSpec(
            url=f"{root}/",
            html=_html_doc(
                title="TrustVault Legal & Compliance Center",
                nav_links=nav,
                canonical=f"{root}/",
                body="<h1>TrustVault Legal Center</h1><p>Official privacy, refund, and terms documentation.</p>",
            ),
        ),
        f"{root}/privacy-policy": MockPageSpec(
            url=f"{root}/privacy-policy",
            html=_html_doc(
                title="Privacy Policy - TrustVault",
                nav_links=nav,
                canonical=f"{root}/privacy-policy",
                body=(
                    "<h1>Privacy Policy</h1>"
                    "<p>Effective Date: January 1, 2026</p>"
                    "<h2>Data Retention and Deletion</h2>"
                    "<p>Customer account records are encrypted with AES-256 and deleted within 30 days of a verified deletion request.</p>"
                ),
            ),
        ),
        f"{root}/terms-of-service": MockPageSpec(
            url=f"{root}/terms-of-service",
            html=_html_doc(
                title="Terms of Service - TrustVault",
                nav_links=nav,
                canonical=f"{root}/terms-of-service",
                body=(
                    "<h1>Terms of Service</h1>"
                    "<h2>Service Level Agreement</h2>"
                    "<p>TrustVault commits to 99.9% monthly uptime. Downtime exceeding 43 minutes in a month qualifies for a 10% service credit.</p>"
                ),
            ),
        ),
        f"{root}/refund-policy": MockPageSpec(
            url=f"{root}/refund-policy",
            html=_html_doc(
                title="Refund Policy - TrustVault",
                nav_links=nav,
                canonical=f"{root}/refund-policy",
                body=(
                    "<h1>Refund Policy</h1>"
                    "<p>Annual subscriptions are eligible for a prorated refund within 14 days of renewal. Duplicate billing errors are refunded in full within 3 business days.</p>"
                ),
            ),
        ),
        f"{root}/faq": MockPageSpec(
            url=f"{root}/faq",
            html=_html_doc(
                title="Frequently Asked Questions - TrustVault",
                nav_links=nav,
                canonical=f"{root}/faq",
                body=(
                    "<h1>Frequently Asked Questions</h1>"
                    "<h3>Does TrustVault sell customer data?</h3>"
                    "<p>No. TrustVault never sells or shares personal data with third-party data brokers.</p>"
                ),
            ),
        ),
    }
    return WebsiteFixture(
        name="trustvault_policy_heavy",
        domain_kind="policy_heavy",
        root_url=f"{root}/",
        pages=pages,
        expected_relevant_urls={
            f"{root}/privacy-policy",
            f"{root}/terms-of-service",
            f"{root}/refund-policy",
            f"{root}/faq",
        },
        expected_page_labels={
            f"{root}/privacy-policy": {"policy"},
            f"{root}/terms-of-service": {"policy"},
            f"{root}/refund-policy": {"policy"},
            f"{root}/faq": {"faq"},
        },
        expected_entities=[],
        expected_policy_urls={
            f"{root}/privacy-policy",
            f"{root}/terms-of-service",
            f"{root}/refund-policy",
            f"{root}/faq",
        },
        policy_queries=[
            ("How long does TrustVault take to delete account data after a deletion request?", {f"{root}/privacy-policy"}, ["30 days", "AES-256"]),
            ("What uptime SLA credit applies if there is downtime?", {f"{root}/terms-of-service"}, ["99.9%", "10%"]),
        ],
    )


# ── 7. JS-Rendered / Next.js __NEXT_DATA__ Website ──────────────────────────

def build_nextjs_fixture() -> WebsiteFixture:
    root = "https://nextcraft.demo.test"
    nav = [("/catalog", "Catalog"), ("/faq", "FAQ")]
    next_data = {
        "props": {
            "pageProps": {
                "products": [
                    {
                        "id": "nc-1",
                        "name": "Nordic Oak Standing Desk",
                        "description": "Dual-motor electric height-adjustable solid oak desk with memory presets.",
                        "category": "Office Furniture",
                        "price": 649,
                        "currency": "USD",
                        "url": f"{root}/catalog/nordic-oak-desk",
                    },
                    {
                        "id": "nc-2",
                        "name": "ErgoMesh Pro Task Chair",
                        "description": "Breathable lumbar-support ergonomic office chair rated for 12-hour sessions.",
                        "category": "Office Furniture",
                        "price": 389,
                        "currency": "USD",
                        "url": f"{root}/catalog/ergomesh-chair",
                    },
                ]
            }
        }
    }
    pages = {
        f"{root}/": MockPageSpec(
            url=f"{root}/",
            html=_html_doc(
                title="NextCraft Workspace Gear",
                nav_links=nav,
                canonical=f"{root}/",
                body="<h1>NextCraft Workspace Gear</h1><p>Modern standing desks and ergonomic chairs.</p>",
            ),
        ),
        f"{root}/catalog": MockPageSpec(
            url=f"{root}/catalog",
            html=_html_doc(
                title="Workspace Catalog - NextCraft",
                nav_links=nav,
                canonical=f"{root}/catalog",
                body=(
                    "<h1>Workspace Catalog</h1>"
                    f'<script id="__NEXT_DATA__" type="application/json">{json.dumps(next_data)}</script>'
                    "<p>Explore ergonomic desks and seating built for home offices.</p>"
                ),
            ),
        ),
        f"{root}/faq": MockPageSpec(
            url=f"{root}/faq",
            html=_html_doc(
                title="Warranty and Shipping FAQ - NextCraft",
                nav_links=nav,
                canonical=f"{root}/faq",
                body=(
                    "<h1>Warranty FAQ</h1>"
                    "<h3>How long is the standing desk motor warranty?</h3>"
                    "<p>All NextCraft standing desks carry a 7-year warranty on motors and steel frames.</p>"
                ),
            ),
        ),
    }
    _add_entity_detail_pages(pages, next_data["props"]["pageProps"]["products"], nav_links=nav)
    return WebsiteFixture(
        name="nextcraft_js_rendered",
        domain_kind="js_rendered",
        root_url=f"{root}/",
        pages=pages,
        expected_relevant_urls={f"{root}/catalog", f"{root}/faq"},
        expected_page_labels={
            f"{root}/catalog": {"entity_listing"},
            f"{root}/faq": {"faq"},
        },
        expected_entities=[
            GroundTruthEntity("Nordic Oak Standing Desk", "product", 649.0, "USD", "Office Furniture"),
            GroundTruthEntity("ErgoMesh Pro Task Chair", "product", 389.0, "USD", "Office Furniture"),
        ],
        expected_policy_urls={f"{root}/faq"},
        recommendation_queries=[
            ("ergonomic mesh office chair", {"ErgoMesh Pro Task Chair"}),
        ],
        policy_queries=[
            ("How long is the warranty on standing desk motors?", {f"{root}/faq"}, ["7-year"]),
        ],
    )


# ── 8. Multi-Entity / Previously Unseen Domain (Coworking & Event Spaces) ───

def build_unseen_multi_entity_fixture() -> WebsiteFixture:
    root = "https://workhive.demo.test"
    nav = [
        ("/spaces", "Workspaces & Meeting Rooms"),
        ("/membership-rules", "Membership Rules"),
    ]
    e1 = {
        "@context": "https://schema.org",
        "@type": "CoworkingSpace",
        "name": "Dedicated Quiet Desk Pod",
        "description": "Sound-dampened dedicated desk with dual 4K monitor arm and lockable pedestal.",
        "category": "Workspaces",
        "url": f"{root}/spaces/quiet-desk-pod",
        "offers": {"@type": "Offer", "price": "320", "priceCurrency": "USD"},
    }
    e2 = {
        "@context": "https://schema.org",
        "@type": "MeetingRoom",
        "name": "Boardroom 12-Person Studio",
        "description": "Glass conference room with 4K video conferencing, whiteboard wall, and espresso bar.",
        "category": "Meeting Rooms",
        "url": f"{root}/spaces/boardroom-12",
        "offers": {"@type": "Offer", "price": "95", "priceCurrency": "USD"},
    }
    e3 = {
        "@context": "https://schema.org",
        "@type": "Event",
        "name": "Founder Pitch Night Pass",
        "description": "Monthly startup demo evening with investor Q&A and networking dinner.",
        "category": "Community Events",
        "url": f"{root}/spaces/founder-pitch-night",
        "offers": {"@type": "Offer", "price": "25", "priceCurrency": "USD"},
    }
    pages = {
        f"{root}/": MockPageSpec(
            url=f"{root}/",
            html=_html_doc(
                title="WorkHive Flexible Workspaces",
                nav_links=nav,
                canonical=f"{root}/",
                body="<h1>WorkHive Flexible Workspaces</h1><p>Private desk pods, meeting rooms, and founder events.</p>",
            ),
        ),
        f"{root}/spaces": MockPageSpec(
            url=f"{root}/spaces",
            html=_html_doc(
                title="Workspaces, Meeting Rooms and Events - WorkHive",
                nav_links=nav,
                canonical=f"{root}/spaces",
                json_ld=[e1, e2, e3],
                body="<h1>Workspaces, Meeting Rooms and Community Events</h1><p>Reserve spaces by the hour or month.</p>",
            ),
        ),
        f"{root}/membership-rules": MockPageSpec(
            url=f"{root}/membership-rules",
            html=_html_doc(
                title="Membership Rules and Access Policy - WorkHive",
                nav_links=nav,
                canonical=f"{root}/membership-rules",
                body=(
                    "<h1>Membership Rules and Access Policy</h1>"
                    "<h2>Building Access and Guest Policy</h2>"
                    "<p>Dedicated desk members have 24/7 keycard access. Members may host up to 2 guests per day for 3 hours without additional fees.</p>"
                    "<h2>Quiet Zone Etiquette</h2>"
                    "<p>Phone and video calls must be taken inside phone booths or booked meeting rooms rather than open quiet desk zones.</p>"
                ),
            ),
        ),
    }
    _add_entity_detail_pages(pages, [e1, e2, e3], nav_links=nav)
    return WebsiteFixture(
        name="workhive_multi_entity",
        domain_kind="multi_entity_unseen",
        root_url=f"{root}/",
        pages=pages,
        expected_relevant_urls={f"{root}/spaces", f"{root}/membership-rules"},
        expected_page_labels={
            f"{root}/spaces": {"entity_listing"},
            f"{root}/membership-rules": {"policy"},
        },
        expected_entities=[
            GroundTruthEntity("Dedicated Quiet Desk Pod", "coworkingspace", 320.0, "USD", "Workspaces"),
            GroundTruthEntity("Boardroom 12-Person Studio", "meetingroom", 95.0, "USD", "Meeting Rooms"),
            GroundTruthEntity("Founder Pitch Night Pass", "event", 25.0, "USD", "Community Events"),
        ],
        expected_policy_urls={f"{root}/membership-rules"},
        recommendation_queries=[
            ("conference room for 12 people with video conferencing", {"Boardroom 12-Person Studio"}),
            ("dedicated quiet desk workspace", {"Dedicated Quiet Desk Pod"}),
        ],
        policy_queries=[
            ("How many guests can a coworking member bring per day?", {f"{root}/membership-rules"}, ["2 guests", "3 hours"]),
        ],
    )


def all_evaluation_fixtures() -> list[WebsiteFixture]:
    """Return all 8 controlled multi-domain website fixtures."""
    return [
        build_ecommerce_fixture(),
        build_courses_fixture(),
        build_fitness_fixture(),
        build_hotel_fixture(),
        build_services_fixture(),
        build_policy_heavy_fixture(),
        build_nextjs_fixture(),
        build_unseen_multi_entity_fixture(),
    ]
