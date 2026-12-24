"""Parser for Next.js React Server Components (RSC / Flight) responses."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .json_parser import _collect_entities_from_json
from .network_filter import scrub_sensitive_data

# Flight record line format: `<hex-id>:<optional-tag><payload>`
_FLIGHT_RECORD_RE = re.compile(r"^([0-9a-fA-F]+):(.*)$")
_TEXT_CHUNK_RE = re.compile(r"^T([0-9a-fA-F]+),(.*)$", re.DOTALL)
_RSC_REF_RE = re.compile(r"^\$(?:[L@$FYBSh]?[0-9a-fA-F]+|undefined|Sreact\.[a-zA-Z0-9_.]+)$")

FRAMEWORK_PROP_KEYS = {
    "parallelRouterKey",
    "segmentPath",
    "error",
    "errorStyles",
    "errorScripts",
    "template",
    "templateStyles",
    "templateScripts",
    "notFound",
    "notFoundStyles",
    "styles",
    "precedence",
    "crossOrigin",
    "className",
    "style",
    "dangerouslySetInnerHTML",
    "suppressHydrationWarning",
    "charSet",
    "sizes",
    "rel",
    "toastOptions",
    "position",
    "data-widget-id",
}

IGNORED_HTML_TAGS = {"script", "style", "link", "noscript", "svg", "path"}


@dataclass(slots=True)
class RSCParsedData:
    source_url: str
    records_total: int = 0
    module_imports_filtered: int = 0
    unparseable_lines: int = 0
    unresolved_references: list[str] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)
    component_props: list[dict[str, Any]] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    text_fragments: list[str] = field(default_factory=list)
    decoding_incomplete: bool = False
    warnings: list[str] = field(default_factory=list)


def is_rsc_payload(content_type: str, body_text: str) -> bool:
    """Detect whether a response is a React Server Components Flight payload."""
    if "text/x-component" in (content_type or "").lower():
        return True
    lines = [ln for ln in (body_text or "").splitlines()[:10] if ln.strip()]
    if not lines:
        return False
    flight_hits = sum(1 for ln in lines if _FLIGHT_RECORD_RE.match(ln))
    return flight_hits >= 2 or (len(lines) == 1 and bool(re.match(r"^[0-9a-fA-F]+:(?:I\[|\[|\{)", lines[0])))


def _is_framework_string(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    if _RSC_REF_RE.match(t):
        return True
    if t.startswith(("/_next/", "static/chunks/", "__PAGE__", "__DEFAULT__")):
        return True
    if t in ("$", "children", "404", "This page could not be found.", "404: This page could not be found."):
        return True
    return False


def _clean_props(props: dict[str, Any], unresolved: set[str]) -> dict[str, Any]:
    """Filter framework/styling props and record unresolved Flight references."""
    cleaned: dict[str, Any] = {}
    for key, val in props.items():
        if key in FRAMEWORK_PROP_KEYS or key.startswith(("aria-", "data-nextjs")):
            continue
        if isinstance(val, str) and _RSC_REF_RE.match(val):
            if val != "$undefined":
                unresolved.add(val)
            cleaned[key] = val
            continue
        if key == "children":
            continue
        if isinstance(val, dict):
            sub = _clean_props(val, unresolved)
            if sub:
                cleaned[key] = sub
        elif val not in (None, "", [], {}):
            cleaned[key] = val
    return cleaned


def _walk_flight_node(
    node: Any,
    *,
    metadata: dict[str, str],
    component_props: list[dict[str, Any]],
    text_fragments: list[str],
    unresolved: set[str],
    depth: int = 0,
) -> None:
    if depth > 25 or node is None:
        return

    if isinstance(node, str):
        if _RSC_REF_RE.match(node):
            if node != "$undefined":
                unresolved.add(node)
        elif not _is_framework_string(node) and len(node.strip()) >= 3:
            text_fragments.append(node.strip())
        return

    if isinstance(node, list):
        # React element tuple: ["$", tag_or_ref, key, props]
        if len(node) >= 4 and node[0] == "$":
            tag = node[1]
            props = node[3] if isinstance(node[3], dict) else {}

            if isinstance(tag, str):
                if tag in IGNORED_HTML_TAGS:
                    return
                if tag == "title":
                    child = props.get("children")
                    if isinstance(child, str) and child.strip() and "404" not in child:
                        metadata.setdefault("title", child.strip())
                    return
                if tag == "meta":
                    name = props.get("name") or props.get("property")
                    content = props.get("content")
                    if isinstance(name, str) and isinstance(content, str) and content.strip():
                        if name.lower() in ("description", "og:title", "og:description", "og:image", "keywords", "author"):
                            metadata.setdefault(name.lower(), content.strip())
                    return

                if _RSC_REF_RE.match(tag):
                    unresolved.add(tag)

            # Inspect non-framework component props (may hold structured application data!)
            filtered_props = _clean_props(props, unresolved)
            if filtered_props:
                # Keep props that contain meaningful non-reference values
                meaningful_values = {
                    k: v
                    for k, v in filtered_props.items()
                    if not (isinstance(v, str) and _RSC_REF_RE.match(v))
                }
                if meaningful_values and not (
                    set(meaningful_values.keys()) <= {"href", "src", "lang", "params", "searchParams"}
                ):
                    component_props.append(filtered_props)

            # Recurse into children (excluding Next.js embedded notFound error subtrees)
            if "children" in props:
                _walk_flight_node(
                    props["children"],
                    metadata=metadata,
                    component_props=component_props,
                    text_fragments=text_fragments,
                    unresolved=unresolved,
                    depth=depth + 1,
                )
            return

        # Regular JSON array inside Flight stream
        for item in node:
            _walk_flight_node(
                item,
                metadata=metadata,
                component_props=component_props,
                text_fragments=text_fragments,
                unresolved=unresolved,
                depth=depth + 1,
            )
        return

    if isinstance(node, dict):
        # Skip Next.js router notFound templates so 404 boilerplate isn't treated as page content
        for k, v in node.items():
            if k in FRAMEWORK_PROP_KEYS:
                continue
            _walk_flight_node(
                v,
                metadata=metadata,
                component_props=component_props,
                text_fragments=text_fragments,
                unresolved=unresolved,
                depth=depth + 1,
            )


def parse_rsc_payload(body_text: str, *, source_url: str = "") -> RSCParsedData:
    """Parse Next.js Flight / RSC payload without assuming every line is valid JSON."""
    result = RSCParsedData(source_url=source_url)
    if not body_text or not body_text.strip():
        result.decoding_incomplete = True
        return result

    unresolved: set[str] = set()
    parsed_json_records: list[Any] = []

    for raw_line in body_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = _FLIGHT_RECORD_RE.match(line)
        if not match:
            result.unparseable_lines += 1
            continue

        result.records_total += 1
        _record_id, payload = match.group(1), match.group(2)

        if not payload:
            continue

        # Module import record: e.g. 3:I[3690,["chunks/..."],"default"]
        if payload.startswith("I["):
            result.module_imports_filtered += 1
            continue

        # Preload hint / stylesheet hint / debug / error records
        if payload.startswith(("HL[", "HINT[", "D{")):
            result.module_imports_filtered += 1
            continue

        if payload.startswith("E{"):
            result.warnings.append(f"RSC stream reported a server error record in {source_url}.")
            result.decoding_incomplete = True
            continue

        # Text chunk record: e.g. a:T1f,Some plain text...
        text_match = _TEXT_CHUNK_RE.match(payload)
        if text_match:
            chunk_text = text_match.group(2).strip()
            if chunk_text and not _is_framework_string(chunk_text):
                result.text_fragments.append(chunk_text)
            continue

        # Attempt JSON parse for element trees / data records
        try:
            decoded = json.loads(payload)
        except json.JSONDecodeError:
            result.unparseable_lines += 1
            continue

        sanitized = scrub_sensitive_data(decoded)
        parsed_json_records.append(sanitized)
        _walk_flight_node(
            sanitized,
            metadata=result.metadata,
            component_props=result.component_props,
            text_fragments=result.text_fragments,
            unresolved=unresolved,
        )

    # Try extracting structured business entities from component props and parsed data records
    extracted_entities: list[dict[str, Any]] = []
    for prop_dict in result.component_props:
        found = _collect_entities_from_json(prop_dict, source_url=source_url, max_items=30)
        for ent in found:
            ent["extraction_source"] = "rsc_payload"
        extracted_entities.extend(found)

    if not extracted_entities:
        for rec in parsed_json_records:
            if isinstance(rec, (dict, list)):
                found = _collect_entities_from_json(rec, source_url=source_url, max_items=30)
                for ent in found:
                    ent["extraction_source"] = "rsc_payload"
                extracted_entities.extend(found)

    # Deduplicate text fragments while preserving order
    dedup_texts: list[str] = []
    seen_texts: set[str] = set()
    for frag in result.text_fragments:
        if frag not in seen_texts:
            seen_texts.add(frag)
            dedup_texts.append(frag)

    result.text_fragments = dedup_texts[:50]
    result.entities = extracted_entities
    result.unresolved_references = sorted(unresolved)[:40]

    # Mark decoding incomplete if lines failed to parse or client-component refs exist without extracted entities
    if (
        result.unparseable_lines > 0
        or (result.unresolved_references and not result.entities)
    ):
        result.decoding_incomplete = True

    return result
