"""Cross-source and repeated-crawl entity deduplication with complementary field merging."""

from __future__ import annotations

import re

from web_crawl.recommendation.ingestion.semantic_builder import build_semantic_text, compute_content_hash
from web_crawl.recommendation.schemas.entity import UniversalEntity

_NORM_NAME_RE = re.compile(r"[^a-z0-9]+")


def _normalized_name_key(entity: UniversalEntity) -> str:
    clean = _NORM_NAME_RE.sub(" ", entity.name.lower()).strip()
    return f"{entity.website_id}:{entity.entity_type}:{clean}"


def merge_entities(primary: UniversalEntity, secondary: UniversalEntity) -> UniversalEntity:
    """Merge complementary non-null fields from secondary into primary."""
    merged = primary.model_copy(deep=True)

    if not merged.description or (
        secondary.description and len(secondary.description) > len(merged.description) + 15
    ):
        merged.description = secondary.description

    if not merged.category and secondary.category:
        merged.category = secondary.category

    if secondary.tags:
        seen_tags = {t.lower() for t in merged.tags}
        for tag in secondary.tags:
            if tag.lower() not in seen_tags:
                seen_tags.add(tag.lower())
                merged.tags.append(tag)

    for k, v in secondary.attributes.items():
        if k not in merged.attributes or merged.attributes[k] is None:
            merged.attributes[k] = v

    if secondary.image_urls:
        for img in secondary.image_urls:
            if img not in merged.image_urls:
                merged.image_urls.append(img)

    if not merged.source_url and secondary.source_url:
        merged.source_url = secondary.source_url

    if secondary.relationships:
        existing_rels = {(r.relation, r.target_name, r.target_id) for r in merged.relationships}
        for rel in secondary.relationships:
            sig = (rel.relation, rel.target_name, rel.target_id)
            if sig not in existing_rels:
                existing_rels.add(sig)
                merged.relationships.append(rel)

    for src in secondary.provenance.extraction_sources:
        if src not in merged.provenance.extraction_sources:
            merged.provenance.extraction_sources.append(src)

    merged.semantic_text = build_semantic_text(merged)
    merged.content_hash = compute_content_hash(merged)
    return merged


def deduplicate_entities(entities: list[UniversalEntity]) -> tuple[list[UniversalEntity], int]:
    """Deduplicate entities by stable ID, source URL, or (website_id, entity_type, name)."""
    by_id: dict[str, UniversalEntity] = {}
    url_index: dict[str, str] = {}
    name_index: dict[str, str] = {}
    duplicates_removed = 0

    for entity in entities:
        existing_id: str | None = None
        if entity.id in by_id:
            existing_id = entity.id
        elif entity.source_url and entity.source_url in url_index:
            cand_id = url_index[entity.source_url]
            if by_id[cand_id].entity_type == entity.entity_type and by_id[cand_id].name.lower() == entity.name.lower():
                existing_id = cand_id
        else:
            nkey = _normalized_name_key(entity)
            if nkey in name_index:
                existing_id = name_index[nkey]

        if existing_id is not None:
            by_id[existing_id] = merge_entities(by_id[existing_id], entity)
            duplicates_removed += 1
        else:
            by_id[entity.id] = entity
            if entity.source_url:
                url_index[entity.source_url] = entity.id
            name_index[_normalized_name_key(entity)] = entity.id

    return list(by_id.values()), duplicates_removed
