"""Tests for Phase 3: multilingual query parsing, filter validation, SQL safety, and strict filtering."""

from __future__ import annotations

from web_crawl.recommendation.query.filter_builder import build_postgres_filter_clauses, validate_filters
from web_crawl.recommendation.query.parser import QueryParser
from web_crawl.recommendation.retrieval.metadata_filter import apply_hard_filters, entity_matches_filter
from web_crawl.recommendation.schemas.entity import UniversalEntity
from web_crawl.recommendation.schemas.query import FilterOperator, MetadataFilter
from web_crawl.recommendation.schemas.registry import SchemaRegistry


def test_english_budget_and_difficulty_query_parsing() -> None:
    registry = SchemaRegistry()
    parser = QueryParser(registry)
    parsed = parser.parse_deterministic("Recommend a beginner muscle-building course under 2,000 baht.")

    assert parsed.entity_type == "course"
    assert parsed.soft_preferences.get("difficulty") == "beginner"
    price_filters = [f for f in parsed.hard_filters if f.field == "price"]
    assert len(price_filters) == 1
    assert price_filters[0].operator == FilterOperator.LTE
    assert price_filters[0].value == 2000.0
    assert price_filters[0].currency == "THB"


def test_multilingual_thai_and_chinese_query_parsing() -> None:
    parser = QueryParser(SchemaRegistry())

    th = parser.parse_deterministic("แนะนำคอร์สเริ่มต้นสร้างกล้ามเนื้อไม่เกิน 2000 บาท")
    assert th.language == "th"
    assert th.entity_type == "course"
    assert th.soft_preferences.get("difficulty") == "beginner"
    assert any(f.field == "price" and f.value == 2000.0 and f.currency == "THB" for f in th.hard_filters)

    zh = parser.parse_deterministic("推荐低于50美元的初学者瑜伽课程")
    assert zh.language == "zh"
    assert zh.entity_type == "course"
    assert zh.soft_preferences.get("difficulty") == "beginner"
    assert any(f.field == "price" and f.value == 50.0 and f.currency == "USD" for f in zh.hard_filters)


def test_strict_filter_never_matches_missing_attributes_or_unknown_currency() -> None:
    missing_price_entity = UniversalEntity(
        id="s1:hotel:1",
        website_id="s1",
        entity_type="hotel",
        name="Mystery Hotel",
        attributes={"location": "Bangkok"},
        semantic_text="Hotel: Mystery Hotel. Location: Bangkok.",
    )
    unknown_currency_entity = UniversalEntity(
        id="s1:hotel:2",
        website_id="s1",
        entity_type="hotel",
        name="No Currency Hotel",
        attributes={"price": 500, "location": "Bangkok"},
        semantic_text="Hotel: No Currency Hotel. Price: 500.",
    )
    free_entity = UniversalEntity(
        id="s1:course:3",
        website_id="s1",
        entity_type="course",
        name="Free Intro",
        attributes={"price": 0.0, "is_free": True},
        semantic_text="Course: Free Intro. Price: free.",
    )
    valid_thb_entity = UniversalEntity(
        id="s1:hotel:4",
        website_id="s1",
        entity_type="hotel",
        name="Budget Stay",
        attributes={"price": 1500.0, "currency": "THB", "location": "Bangkok"},
        semantic_text="Hotel: Budget Stay. Price: 1500 THB.",
    )

    budget_filter = MetadataFilter(field="price", operator=FilterOperator.LTE, value=2000, currency="THB")
    assert entity_matches_filter(missing_price_entity, budget_filter) is False
    assert entity_matches_filter(unknown_currency_entity, budget_filter) is False
    assert entity_matches_filter(free_entity, budget_filter) is True
    assert entity_matches_filter(valid_thb_entity, budget_filter) is True


def test_parameterized_postgres_filter_clauses_prevent_sql_injection() -> None:
    registry = SchemaRegistry()
    parser = QueryParser(registry)
    q = parser.parse_deterministic("Recommend a hotel in Bangkok under 2000 baht")
    # Inject a malicious filter field name and ensure validate_filters drops it
    q.hard_filters.append(
        MetadataFilter(field="price; DROP TABLE rec_entities;--", operator=FilterOperator.EQ, value="1")
    )
    validated, warnings = validate_filters(q, registry)
    assert any("unsafe" in w.lower() for w in warnings)

    clauses, params = build_postgres_filter_clauses(validated)
    joined_sql = " AND ".join(clauses)
    assert "DROP TABLE" not in joined_sql
    assert "%s" in joined_sql
    assert 2000.0 in params
    assert "%Bangkok%" in params
