"""Deterministic-first business data extraction with optional schema-based LLM fallback."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from .config import PipelineConfig
from .html_parser import parse_html_content
from .json_parser import parse_api_response
from .network_filter import process_network_events, scrub_sensitive_data
from .normalizer import deduplicate_and_merge_entities, normalize_whitespace
from .response_validator import CrawlStatus, validate_response
from .rsc_parser import parse_rsc_payload
from .structured_data_parser import parse_structured_data

logger = logging.getLogger("web_crawl.extractor")


async def _run_llm_fallback(
    *,
    main_text: str,
    title: str | None,
    source_url: str,
    config: PipelineConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run strict schema-based LLM extraction ONLY when enabled and deterministic extraction is insufficient."""
    warnings: list[str] = []
    if not config.llm.enabled:
        return [], warnings
    if not config.llm.api_key:
        warnings.append("LLM fallback enabled, but no API key found (set LLM_API_KEY, OPENAI_API_KEY, or GROQ_API_KEY).")
        return [], warnings

    trimmed_text = main_text[: config.llm.max_input_chars].strip()
    if len(trimmed_text) < 50:
        return [], warnings

    prompt = (
        "Extract structured business entities (courses, products, services, articles, coaches/people, events) "
        "from the cleaned webpage text below.\n"
        "Rules:\n"
        "- Return ONLY valid JSON matching {\"entities\": [...]}.\n"
        "- Each entity may include ONLY fields explicitly supported by the text: "
        "entity_type, name, description, price, currency, category, level, provider, rating, review_count, url.\n"
        "- NEVER invent, infer, or hallucinate missing fields. Omit unknown fields.\n"
        "- If no clear business entities exist, return {\"entities\": []}.\n\n"
        f"Page URL: {source_url}\n"
        f"Page Title: {title or ''}\n\n"
        f"Cleaned Page Content:\n{trimmed_text}"
    )

    try:
        import litellm  # Provided via crawl4ai's unclecode-litellm dependency

        resp = await litellm.acompletion(
            model=config.llm.provider,
            api_key=config.llm.api_key,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are a strict, non-hallucinating structured data extractor."},
                {"role": "user", "content": prompt},
            ],
        )
        content = resp.choices[0].message.content or ""
        parsed = json.loads(content)
        raw_list = parsed.get("entities") if isinstance(parsed, dict) else []
        entities: list[dict[str, Any]] = []
        if isinstance(raw_list, list):
            for item in raw_list:
                if isinstance(item, dict) and item.get("name"):
                    item["extraction_source"] = "llm_fallback"
                    item["source_url"] = source_url
                    entities.append(item)
        return entities, warnings
    except Exception as exc:
        logger.warning("LLM fallback extraction failed: %s", exc)
        warnings.append(f"LLM fallback extraction failed: {exc}")
        return [], warnings


async def extract_page_data(
    *,
    source_url: str,
    final_url: str | None,
    status_code: int | None,
    redirected_status_code: int | None,
    crawl4ai_success: bool | None,
    error_message: str | None,
    html: str,
    crawl4ai_metadata: dict[str, Any] | None = None,
    network_requests: list[dict[str, Any]] | None = None,
    config: PipelineConfig | None = None,
    debug_artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full deterministic-first extraction & validation pipeline on one crawled page."""
    cfg = config or PipelineConfig()
    effective_url = final_url or source_url
    warnings: list[str] = []
    extraction_methods: list[str] = []
    raw_entities: list[dict[str, Any]] = []

    # 1. Embedded structured data (JSON-LD, Microdata, OpenGraph/Meta, __NEXT_DATA__, inline Flight)
    structured = parse_structured_data(html or "", source_url=effective_url)
    warnings.extend(structured.warnings)
    if structured.entities:
        raw_entities.extend(structured.entities)
        extraction_methods.append("structured_data")
    if structured.inline_rsc_entities:
        raw_entities.extend(structured.inline_rsc_entities)
        extraction_methods.append("inline_rsc")

    # 2. Network response filtering & parsing (Fetch/XHR JSON, XML, text, and RSC text/x-component)
    net_summary = process_network_events(
        network_requests,
        settings=cfg.network,
        page_url=effective_url,
    )
    warnings.extend(net_summary.warnings)

    useful_api_responses: list[dict[str, Any]] = []
    rsc_incomplete_count = 0
    rsc_metadata: dict[str, str] = {}

    for resp in net_summary.filtered_responses:
        if resp.detected_format == "rsc":
            rsc_parsed = parse_rsc_payload(resp.body_text, source_url=resp.url)
            warnings.extend(rsc_parsed.warnings)
            if rsc_parsed.metadata:
                for mk, mv in rsc_parsed.metadata.items():
                    rsc_metadata.setdefault(mk, mv)
            if rsc_parsed.entities:
                raw_entities.extend(rsc_parsed.entities)
                if "rsc_payload" not in extraction_methods:
                    extraction_methods.append("rsc_payload")
            if rsc_parsed.decoding_incomplete:
                rsc_incomplete_count += 1
            # Only surface RSC responses that carry actual business entities or non-shell component props
            if rsc_parsed.entities or rsc_parsed.component_props:
                useful_api_responses.append(
                    {
                        "url": resp.url,
                        "status": resp.status,
                        "method": resp.method,
                        "resource_type": resp.resource_type,
                        "format": "rsc",
                        "records_parsed": rsc_parsed.records_total,
                        "module_imports_filtered": rsc_parsed.module_imports_filtered,
                        "unresolved_references_count": len(rsc_parsed.unresolved_references),
                        "decoding_incomplete": rsc_parsed.decoding_incomplete,
                        "extracted_entity_count": len(rsc_parsed.entities),
                        "metadata": rsc_parsed.metadata,
                    }
                )
        elif resp.detected_format in ("json", "xml", "text"):
            api_parsed = parse_api_response(
                resp,
                max_items=cfg.network.max_stored_payload_items,
                max_text_preview_chars=cfg.network.max_text_preview_chars,
            )
            warnings.extend(api_parsed.warnings)
            if api_parsed.entities:
                raw_entities.extend(api_parsed.entities)
                method_tag = f"{api_parsed.format}_api"
                if method_tag not in extraction_methods:
                    extraction_methods.append(method_tag)
            if api_parsed.is_business_data and api_parsed.summary:
                useful_api_responses.append(api_parsed.summary)

    # 3. Rendered HTML cleaning, main content, internal links, tables, and generic repeating cards
    html_parsed = parse_html_content(html or "", base_url=effective_url)
    if rsc_incomplete_count > 0:
        warnings.append(
            f"{rsc_incomplete_count} RSC payload(s) had incomplete/client-referenced decoding; using rendered HTML fallback."
        )
    if html_parsed.entities:
        raw_entities.extend(html_parsed.entities)
        extraction_methods.append("html_cards")
    if html_parsed.main_text and "html_main_content" not in extraction_methods:
        extraction_methods.append("html_main_content")

    # 4. Merge page metadata cleanly (structured HTML meta -> Crawl4AI meta -> RSC meta)
    page_metadata: dict[str, Any] = {}
    for src_meta in (structured.metadata, crawl4ai_metadata or {}, rsc_metadata):
        if isinstance(src_meta, dict):
            for k, v in src_meta.items():
                if v not in (None, "", []):
                    val = normalize_whitespace(v) if isinstance(v, str) else v
                    if val is not None:
                        page_metadata.setdefault(str(k), val)
    if html_parsed.title and not page_metadata.get("title"):
        page_metadata["title"] = html_parsed.title
    page_metadata = scrub_sensitive_data(page_metadata)

    # 5. Normalize and deduplicate deterministic entities
    normalized_entities = deduplicate_and_merge_entities(raw_entities, base_url=effective_url)

    # 6. Independent HTTP/error/auth/empty-page validation
    has_useful_data = bool(normalized_entities or useful_api_responses or html_parsed.tables)
    validation = validate_response(
        source_url=source_url,
        final_url=effective_url,
        status_code=status_code,
        redirected_status_code=redirected_status_code,
        crawl4ai_success=crawl4ai_success,
        error_message=error_message,
        title=page_metadata.get("title"),
        main_text=html_parsed.main_text,
        has_useful_data=has_useful_data,
        failed_network_requests=net_summary.failed_requests,
    )
    warnings.extend(validation.warnings)
    errors = list(validation.errors)

    # Add informative note if page loaded but an optional auth check returned 401/403
    if validation.is_valid and net_summary.auth_endpoint_statuses:
        unauth = [a for a in net_summary.auth_endpoint_statuses if a["status"] in (401, 403)]
        if unauth and not normalized_entities:
            warnings.append(
                f"Detected {len(unauth)} unauthenticated API endpoint(s) (HTTP {unauth[0]['status']}); "
                "some private data may require login."
            )

    # 7. Optional schema-based LLM fallback ONLY when enabled, page is valid, and deterministic entities are scarce
    if (
        cfg.llm.enabled
        and validation.is_valid
        and len(normalized_entities) < cfg.llm.min_deterministic_entities
    ):
        llm_entities, llm_warnings = await _run_llm_fallback(
            main_text=html_parsed.main_text,
            title=page_metadata.get("title"),
            source_url=effective_url,
            config=cfg,
        )
        warnings.extend(llm_warnings)
        if llm_entities:
            normalized_entities = deduplicate_and_merge_entities(
                raw_entities + llm_entities,
                base_url=effective_url,
            )
            extraction_methods.append("llm_fallback")

    # Deduplicate warnings while preserving order
    dedup_warnings = list(dict.fromkeys(w for w in warnings if w))
    dedup_errors = list(dict.fromkeys(e for e in errors if e))

    if not validation.is_valid:
        extraction_method_str = "none"
    elif extraction_methods:
        prefix = "hybrid" if "llm_fallback" in extraction_methods else "deterministic"
        extraction_method_str = f"{prefix}:{'+'.join(dict.fromkeys(extraction_methods))}"
    else:
        extraction_method_str = "deterministic:minimal"

    # Build clean, compact processed output schema
    output: dict[str, Any] = {
        "source_url": source_url,
        "final_url": effective_url,
        "http_status": validation.http_status,
        "crawl_status": validation.crawl_status.value,
        "page_metadata": page_metadata,
        "main_content": {
            "title": page_metadata.get("title"),
            "headings": html_parsed.headings,
            "text": html_parsed.main_text if validation.is_valid else "",
            "tables": html_parsed.tables if validation.is_valid else [],
        },
        "extracted_entities": normalized_entities if validation.is_valid else [],
        "relevant_internal_links": html_parsed.relevant_internal_links if validation.is_valid else [],
        "useful_api_responses": useful_api_responses if validation.is_valid else [],
        "extraction_method": extraction_method_str,
        "warnings": dedup_warnings,
        "errors": dedup_errors,
        "crawl_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    if debug_artifacts:
        output["debug_artifacts"] = debug_artifacts

    return output
