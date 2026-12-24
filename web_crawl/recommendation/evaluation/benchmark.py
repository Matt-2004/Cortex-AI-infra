"""Multi-domain, multilingual, website-holdout benchmark comparing retrieval & reranking modes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from web_crawl.recommendation.config import RecommendationConfig
from web_crawl.recommendation.evaluation.metrics import (
    catalog_coverage,
    constraint_violation_rate,
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    summarize_latencies,
)
from web_crawl.recommendation.pipeline import RecommendationPipeline


@dataclass(slots=True)
class BenchmarkCase:
    name: str
    query: str
    website_id: str | None
    expected_name_substrings: list[str]
    scenario: str
    expect_empty: bool = False
    top_k: int = 3


def build_multidomain_fixture_payloads(
    fitlab_json_path: Path | None = None,
) -> list[tuple[str, str, Any]]:
    """Build heterogeneous multi-website, multi-domain payloads including unseen entity types."""
    payloads: list[tuple[str, str, Any]] = []

    # Domain 1: Real crawled FitLab courses (if available) or fallback courses
    if fitlab_json_path and fitlab_json_path.exists():
        fitlab_data = json.loads(fitlab_json_path.read_text(encoding="utf-8"))
        payloads.append(("fitlab", "https://fit-lab-psi.vercel.app/courses", fitlab_data))
    else:
        payloads.append(
            (
                "fitlab",
                "https://fit-lab-psi.vercel.app/courses",
                {
                    "courses": [
                        {
                            "id": "c1",
                            "title": "Strength Primer: Seven Days",
                            "description": "A free beginner introduction to resistance training and muscle building with dumbbells.",
                            "price": 0,
                            "currency": "USD",
                            "level": "Beginner",
                            "category": "Strength Training",
                            "rating": 4.5,
                        },
                        {
                            "id": "c2",
                            "title": "Barbell Strength Blueprint",
                            "description": "Complete beginner barbell muscle building program over eight weeks.",
                            "price": 49,
                            "currency": "USD",
                            "level": "Beginner",
                            "category": "Strength Training",
                            "rating": 4.8,
                        },
                        {
                            "id": "c3",
                            "title": "Morning Yoga Flow",
                            "description": "Daily morning yoga routine for flexibility, calm breathing, and mobility.",
                            "price": 59,
                            "currency": "USD",
                            "level": "Beginner",
                            "category": "Yoga",
                            "rating": 4.5,
                        },
                    ]
                },
            )
        )

    # Domain 2: Unseen Hotel website (nested structure, THB prices, some missing attributes)
    payloads.append(
        (
            "siamstay",
            "https://siamstay.example.com/hotels",
            {
                "properties": {
                    "listings": [
                        {
                            "id": "h1",
                            "hotel_name": "Riverside Boutique Hotel Bangkok",
                            "summary": "Quiet boutique hotel overlooking the Chao Phraya river with rooftop pool and spa.",
                            "nightly_rate": "1850 THB",
                            "city": "Bangkok",
                            "stars": 4,
                            "avg_rating": 4.7,
                            "amenities": ["pool", "spa", "wifi", "breakfast"],
                            "available": True,
                        },
                        {
                            "id": "h2",
                            "hotel_name": "Grand Luxury Palace Bangkok",
                            "summary": "Five-star luxury hotel in central Bangkok with Michelin dining and private butler.",
                            "nightly_rate": "9500 THB",
                            "city": "Bangkok",
                            "stars": 5,
                            "avg_rating": 4.9,
                            "amenities": ["pool", "spa", "gym", "valet"],
                            "available": True,
                        },
                        {
                            "id": "h3",
                            "hotel_name": "Lanna Garden Resort",
                            "summary": "Peaceful nature retreat surrounded by rice fields and mountain views in Chiang Mai.",
                            "nightly_rate": "1600 THB",
                            "city": "Chiang Mai",
                            "stars": 4,
                            "avg_rating": 4.6,
                            "amenities": ["garden", "wifi", "bikes"],
                            "available": True,
                        },
                        {
                            "id": "h4",
                            "hotel_name": "Mystery Loft Bangkok",
                            "summary": "Minimalist urban stay near BTS station.",
                            # Intentionally missing price & rating to test strict constraint handling!
                            "city": "Bangkok",
                            "available": True,
                        },
                    ]
                }
            },
        )
    )

    # Domain 3: Unseen Restaurant website (different field names & dietary tags)
    payloads.append(
        (
            "bkk_eats",
            "https://bkkeats.example.com/restaurants",
            {
                "restaurants": [
                    {
                        "id": "r1",
                        "restaurant_name": "Green Lotus Vegan Kitchen",
                        "description": "Organic plant-based Thai curries, pad thai, and gluten-free bowls in Bangkok.",
                        "cuisine": "Thai Vegan",
                        "city": "Bangkok",
                        "price": 320,
                        "currency": "THB",
                        "rating": 4.8,
                        "dietary_options": ["vegan", "vegetarian", "gluten-free"],
                    },
                    {
                        "id": "r2",
                        "restaurant_name": "Kuro Ramen House",
                        "description": "Rich slow-simmered tonkotsu pork ramen and crispy gyoza.",
                        "cuisine": "Japanese",
                        "city": "Bangkok",
                        "price": 280,
                        "currency": "THB",
                        "rating": 4.6,
                        "dietary_options": ["pork"],
                    },
                ]
            },
        )
    )

    # Domain 4: Previously unseen custom entity type ("coworking_pass") & e-commerce products
    payloads.append(
        (
            "workhub",
            "https://workhub.example.com/passes",
            {
                "coworking_passes": [
                    {
                        "id": "cw1",
                        "name": "Flex Desk Monthly Pass",
                        "description": "High-speed fiber wifi, quiet phone booths, and unlimited specialty coffee for remote engineers.",
                        "entity_type": "coworking_pass",
                        "price": 4500,
                        "currency": "THB",
                        "city": "Bangkok",
                        "availability": True,
                        "rating": 4.7,
                        "access_hours": "24/7",
                    },
                    {
                        "id": "cw2",
                        "name": "Day Pass Chiang Mai",
                        "description": "Flexible daily coworking desk with ergonomic chairs and meeting room credits.",
                        "entity_type": "coworking_pass",
                        "price": 350,
                        "currency": "THB",
                        "city": "Chiang Mai",
                        "availability": True,
                        "rating": 4.5,
                    },
                ]
            },
        )
    )

    return payloads


def build_benchmark_cases() -> list[BenchmarkCase]:
    """Evaluation cases covering unseen sites, custom types, multilingual, strict filters, and empty sets."""
    return [
        BenchmarkCase(
            name="fitlab_beginner_strength_budget",
            query="Recommend a beginner strength training course under $50",
            website_id="fitlab",
            expected_name_substrings=["Strength Primer", "Full body Strength"],
            scenario="strict_numerical_constraint",
            top_k=3,
        ),
        BenchmarkCase(
            name="fitlab_yoga_flexibility",
            query="Recommend a morning yoga course for flexibility",
            website_id="fitlab",
            expected_name_substrings=["Morning Yoga Flow", "Mobility for Lifters"],
            scenario="semantic_and_keyword",
            top_k=3,
        ),
        BenchmarkCase(
            name="fitlab_marathon_running",
            query="Recommend a course to train for my first marathon",
            website_id="fitlab",
            expected_name_substrings=["Run Your First Marathon"],
            scenario="exact_domain_match",
            top_k=3,
        ),
        BenchmarkCase(
            name="fitlab_thai_multilingual_budget",
            query="แนะนำคอร์สเริ่มต้นฝึกกล้ามเนื้อฟรีหรือราคาไม่เกิน 2000 บาท",
            website_id="fitlab",
            expected_name_substrings=["Strength Primer", "Full body Strength", "Barbell Strength Blueprint"],
            scenario="multilingual_thai",
            top_k=3,
        ),
        BenchmarkCase(
            name="fitlab_chinese_multilingual",
            query="推荐适合初学者的瑜伽课程",
            website_id="fitlab",
            expected_name_substrings=["Morning Yoga Flow"],
            scenario="multilingual_chinese",
            top_k=3,
        ),
        BenchmarkCase(
            name="unseen_hotel_budget_location",
            query="Recommend a boutique hotel in Bangkok under 2000 baht",
            website_id="siamstay",
            expected_name_substrings=["Riverside Boutique Hotel Bangkok"],
            scenario="unseen_website_and_missing_attr",
            top_k=3,
        ),
        BenchmarkCase(
            name="unseen_restaurant_vegan",
            query="Recommend a vegan Thai restaurant in Bangkok under 500 baht",
            website_id="bkk_eats",
            expected_name_substrings=["Green Lotus Vegan Kitchen"],
            scenario="unseen_domain_restaurant",
            top_k=3,
        ),
        BenchmarkCase(
            name="unseen_custom_entity_coworking",
            query="Recommend a coworking_pass in Bangkok with fiber wifi under 5000 baht",
            website_id="workhub",
            expected_name_substrings=["Flex Desk Monthly Pass"],
            scenario="unseen_entity_type",
            top_k=3,
        ),
        BenchmarkCase(
            name="impossible_budget_empty_set",
            query="Recommend a hotel in Bangkok under 50 baht",
            website_id="siamstay",
            expected_name_substrings=[],
            scenario="empty_candidate_set",
            expect_empty=True,
            top_k=3,
        ),
        BenchmarkCase(
            name="ambiguous_fitness_query",
            query="Something good for fat loss and nutrition without fads",
            website_id="fitlab",
            expected_name_substrings=["Fat Loss Without Fads", "Athlete Nutrition Blueprint"],
            scenario="ambiguous_query",
            top_k=3,
        ),
    ]


async def run_benchmark(
    config: RecommendationConfig | None = None,
    *,
    fitlab_json_path: Path | None = None,
    modes: tuple[str, ...] = ("sparse_only", "dense_only", "hybrid_rrf", "hybrid_rerank"),
) -> dict[str, Any]:
    """Run reproducible end-to-end evaluation comparing retrieval and reranking strategies."""
    pipeline = RecommendationPipeline(config=config)
    payloads = build_multidomain_fixture_payloads(fitlab_json_path=fitlab_json_path)
    ingestion_stats: list[dict[str, Any]] = []

    for website_id, src_url, data in payloads:
        res = pipeline.ingest(data, website_id=website_id, source_url=src_url)
        ingestion_stats.append(res.model_dump(mode="json"))

    all_entities = pipeline.repository.list_entities()
    entity_by_id = {e.id: e for e in all_entities}
    catalog_ids = set(entity_by_id.keys())
    cases = build_benchmark_cases()

    mode_results: dict[str, Any] = {}

    for mode in modes:
        precisions: list[float] = []
        recalls: list[float] = []
        ndcgs: list[float] = []
        mrrs: list[float] = []
        hits: list[float] = []
        violation_rates: list[float] = []
        latencies: list[float] = []
        all_rec_ids: list[list[str]] = []
        empty_case_passed = 0
        empty_case_total = 0
        case_details: list[dict[str, Any]] = []

        for case in cases:
            resp = await pipeline.recommend(
                case.query,
                website_id=case.website_id,
                top_k=case.top_k,
                retrieval_mode=mode,
            )
            latencies.append(resp.latency_ms)
            rec_ids = [r.entity_id for r in resp.recommendations]
            all_rec_ids.append(rec_ids)

            # Check strict constraint adherence independently
            parsed_filters = [
                f
                for f in pipeline.query_parser.parse_deterministic(
                    case.query, website_id=case.website_id, top_k=case.top_k
                ).hard_filters
            ]
            rec_entities = [entity_by_id[eid] for eid in rec_ids if eid in entity_by_id]
            cvr = constraint_violation_rate(rec_entities, parsed_filters)
            violation_rates.append(cvr)

            if case.expect_empty:
                empty_case_total += 1
                passed = len(rec_ids) == 0 and bool(resp.suggested_relaxations)
                if passed:
                    empty_case_passed += 1
                case_details.append(
                    {
                        "case": case.name,
                        "scenario": case.scenario,
                        "expect_empty": True,
                        "returned_count": len(rec_ids),
                        "passed": passed,
                        "latency_ms": resp.latency_ms,
                    }
                )
                continue

            # Resolve ground-truth relevant entity IDs for this case's website
            relevant_ids = {
                e.id
                for e in all_entities
                if (case.website_id is None or e.website_id == case.website_id)
                and any(sub.lower() in e.name.lower() for sub in case.expected_name_substrings)
            }

            p_k = precision_at_k(rec_ids, relevant_ids, case.top_k)
            r_k = recall_at_k(rec_ids, relevant_ids, case.top_k)
            n_k = ndcg_at_k(rec_ids, relevant_ids, case.top_k)
            m_v = mrr(rec_ids, relevant_ids)
            h_k = hit_rate_at_k(rec_ids, relevant_ids, case.top_k)

            precisions.append(p_k)
            recalls.append(r_k)
            ndcgs.append(n_k)
            mrrs.append(m_v)
            hits.append(h_k)

            case_details.append(
                {
                    "case": case.name,
                    "scenario": case.scenario,
                    "returned": [r.name for r in resp.recommendations],
                    "ndcg@3": round(n_k, 4),
                    "mrr": round(m_v, 4),
                    "hit@3": round(h_k, 4),
                    "constraint_violation_rate": round(cvr, 4),
                    "latency_ms": resp.latency_ms,
                }
            )

        n_eval = max(1, len(ndcgs))
        mode_results[mode] = {
            "precision@3": round(sum(precisions) / n_eval, 4),
            "recall@3": round(sum(recalls) / n_eval, 4),
            "ndcg@3": round(sum(ndcgs) / n_eval, 4),
            "mrr": round(sum(mrrs) / n_eval, 4),
            "hit_rate@3": round(sum(hits) / n_eval, 4),
            "constraint_violation_rate": round(sum(violation_rates) / max(1, len(violation_rates)), 4),
            "catalog_coverage": round(catalog_coverage(all_rec_ids, catalog_ids), 4),
            "empty_set_handling": f"{empty_case_passed}/{empty_case_total}",
            "latency": summarize_latencies(latencies),
            "cases": case_details,
        }

    return {
        "embedding_model": pipeline.embedding_service.model_name,
        "embedding_version": pipeline.embedding_service.model_version,
        "reranker_model": pipeline.reranker.model_label,
        "total_indexed_entities": len(all_entities),
        "websites_indexed": sorted({e.website_id for e in all_entities}),
        "entity_types_indexed": sorted({e.entity_type for e in all_entities}),
        "modes": mode_results,
    }
