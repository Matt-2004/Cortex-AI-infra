"""Policy & informational document extraction and heading-aware semantic chunking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Tag

from .schemas import (
    CrawlPageIR,
    DocumentChunkRecord,
    DocumentSection,
    ExtractedDocument,
    PageType,
    ProcessingTarget,
)

_EFFECTIVE_DATE_RE = re.compile(
    r"(?:effective\s+date|last\s+updated|updated\s+on|effective\s+as\s+of)\s*[:\-]?\s*"
    r"([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})",
    re.IGNORECASE,
)

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?。！？])\s+")

_DOC_TYPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("refund_policy", re.compile(r"(?:refund|money[\s-]*back|คืนเงิน|退款)", re.IGNORECASE)),
    ("return_policy", re.compile(r"(?:return|exchange|คืนสินค้า|退换货|退货)", re.IGNORECASE)),
    ("shipping_policy", re.compile(r"(?:shipping|delivery|postage|dispatch|จัดส่ง|运费|配送)", re.IGNORECASE)),
    ("cancellation_policy", re.compile(r"(?:cancel|cancellation|termination|ยกเลิก|取消)", re.IGNORECASE)),
    ("privacy_policy", re.compile(r"(?:privacy|personal\s+data|gdpr|cookie|ความเป็นส่วนตัว|隐私)", re.IGNORECASE)),
    ("terms_of_service", re.compile(r"(?:terms\s+of\s+(?:service|use)|terms\s+and\s+conditions|tos|ข้อกำหนด|服务条款)", re.IGNORECASE)),
    ("payment_policy", re.compile(r"(?:payment|billing|invoice|installment|ชำระเงิน|支付)", re.IGNORECASE)),
    ("membership_rules", re.compile(r"(?:membership|subscription\s+rules|freeze|pause|สมาชิก|会员)", re.IGNORECASE)),
    ("faq", re.compile(r"(?:frequently\s+asked|f\.?a\.?q\.?|คำถามที่พบบ่อย|常见问题)", re.IGNORECASE)),
    ("pricing", re.compile(r"(?:pricing|plans?|rates|fees|ราคา|价格)", re.IGNORECASE)),
    ("contact_info", re.compile(r"(?:contact|opening\s+hours|business\s+hours|location|ติดต่อ|联系)", re.IGNORECASE)),
    ("business_info", re.compile(r"(?:about|our\s+story|company|mission|เกี่ยวกับ|关于我们)", re.IGNORECASE)),
]


@dataclass(slots=True)
class DocumentBatchResult:
    documents: list[ExtractedDocument] = field(default_factory=list)
    chunks: list[DocumentChunkRecord] = field(default_factory=list)
    duplicate_documents_skipped: int = 0
    duplicate_chunks_skipped: int = 0
    warnings: list[str] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    """Fast multilingual token count estimate (~4 chars/token for Latin, ~1.5 chars for CJK/Thai/MY)."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return max(1, int(round((ascii_chars / 4.0) + (non_ascii / 1.5))))


def classify_document_type(page: CrawlPageIR) -> str:
    """Infer granular policy/informational document type from URL, title, headings, and page_types."""
    path = urlparse(page.canonical_url).path or ""
    title = page.title or ""
    headings = " ".join(h.get("text", "") for h in page.content.headings[:6])
    probe = f"{path} {title} {headings}"

    for doc_type, pattern in _DOC_TYPE_PATTERNS:
        if pattern.search(probe):
            return doc_type

    if PageType.FAQ.value in page.page_types:
        return "faq"
    if PageType.PRICING.value in page.page_types:
        return "pricing"
    if PageType.CONTACT.value in page.page_types:
        return "contact_info"
    if PageType.POLICY.value in page.page_types:
        return "general_policy"
    return "business_info"


def extract_effective_date(text: str) -> str | None:
    m = _EFFECTIVE_DATE_RE.search((text or "")[:3000])
    return m.group(1).strip() if m else None


def _extract_sections_from_html(raw_html: str, fallback_title: str, fallback_text: str, tables: list[dict[str, Any]]) -> list[DocumentSection]:
    """Preserve heading hierarchy and section wording verbatim from HTML when available."""
    if not raw_html:
        return [
            DocumentSection(
                heading=fallback_title or "Overview",
                level=1,
                heading_path=[fallback_title or "Overview"],
                content=fallback_text,
                tables=tables,
            )
        ]

    soup = BeautifulSoup(raw_html, "lxml")
    for tag in soup.find_all(["script", "style", "noscript", "svg", "nav", "footer", "aside"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup

    sections: list[DocumentSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_heading = fallback_title or "Overview"
    current_level = 1
    current_lines: list[str] = []

    def _flush() -> None:
        nonlocal current_lines
        body = "\n".join(line for line in current_lines if line.strip()).strip()
        if body:
            path = [h for _, h in heading_stack] or [current_heading]
            sections.append(
                DocumentSection(
                    heading=current_heading,
                    level=current_level,
                    heading_path=path,
                    content=body,
                )
            )
        current_lines = []

    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "dt", "dd", "blockquote", "tr"], recursive=True):
        if not isinstance(el, Tag):
            continue
        # Skip nested items inside already-collected table rows or list items
        if el.name == "p" and el.find_parent(["li", "tr", "blockquote"]) is not None:
            continue

        txt = " ".join(el.get_text(" ", strip=True).split()).strip()
        if not txt:
            continue

        if el.name in ("h1", "h2", "h3", "h4"):
            _flush()
            lvl = int(el.name[1])
            while heading_stack and heading_stack[-1][0] >= lvl:
                heading_stack.pop()
            heading_stack.append((lvl, txt))
            current_heading = txt
            current_level = lvl
        elif el.name == "tr":
            cells = [" ".join(c.get_text(" ", strip=True).split()) for c in el.find_all(["th", "td"])]
            row_line = " | ".join(c for c in cells if c)
            if row_line:
                current_lines.append(row_line)
        elif el.name == "li":
            current_lines.append(f"- {txt}")
        elif el.name == "dt":
            current_lines.append(f"Q: {txt}")
        elif el.name == "dd":
            current_lines.append(f"A: {txt}")
        else:
            current_lines.append(txt)

    _flush()

    # Merge tiny intro/metadata-only sections (e.g. "Effective Date: ...") into the next section
    # so short header preambles do not become low-value orphan chunks during RAG retrieval.
    if len(sections) >= 2:
        merged_sections: list[DocumentSection] = []
        i = 0
        while i < len(sections):
            cur = sections[i]
            if (
                i + 1 < len(sections)
                and estimate_tokens(cur.content) < 20
                and cur.level <= sections[i + 1].level
                and "?" not in cur.heading
            ):
                nxt = sections[i + 1]
                sections[i + 1] = nxt.model_copy(
                    update={"content": f"{cur.content}\n{nxt.content}"}
                )
            else:
                merged_sections.append(cur)
            i += 1
        sections = merged_sections

    if not sections and fallback_text:
        sections.append(
            DocumentSection(
                heading=fallback_title or "Overview",
                level=1,
                heading_path=[fallback_title or "Overview"],
                content=fallback_text,
                tables=tables,
            )
        )
    elif sections and tables:
        sections[-1].tables = tables

    return sections


def chunk_document_sections(
    doc: ExtractedDocument,
    *,
    chunk_size_tokens: int = 400,
    chunk_overlap_tokens: int = 75,
    extra_metadata: dict[str, Any] | None = None,
) -> list[DocumentChunkRecord]:
    """Heading-aware semantic chunker preserving policy conditions, sentences, and FAQ pairs."""
    chunks: list[DocumentChunkRecord] = []
    seen_chunk_hashes: set[str] = set()
    chunk_idx = 0

    for section in doc.sections:
        header_prefix = " > ".join(section.heading_path or [section.heading])
        paragraphs = [p.strip() for p in re.split(r"\n{2,}|\n", section.content) if p.strip()]
        if not paragraphs:
            continue

        # Keep Q:/A: FAQ pairs glued together as atomic units where possible
        units: list[str] = []
        i = 0
        while i < len(paragraphs):
            p = paragraphs[i]
            if (
                (p.startswith("Q:") or p.endswith("?"))
                and i + 1 < len(paragraphs)
                and estimate_tokens(p + "\n" + paragraphs[i + 1]) <= chunk_size_tokens
            ):
                units.append(f"{p}\n{paragraphs[i + 1]}")
                i += 2
            else:
                units.append(p)
                i += 1

        # Split any single oversized unit at sentence boundaries (never mid-word)
        bounded_units: list[str] = []
        for u in units:
            if estimate_tokens(u) <= chunk_size_tokens:
                bounded_units.append(u)
            else:
                sentences = _SENTENCE_BOUNDARY_RE.split(u)
                buf = ""
                for s in sentences:
                    candidate = f"{buf} {s}".strip() if buf else s
                    if estimate_tokens(candidate) <= chunk_size_tokens:
                        buf = candidate
                    else:
                        if buf:
                            bounded_units.append(buf)
                        buf = s
                if buf:
                    bounded_units.append(buf)

        # Assemble chunks with token overlap across neighboring units in the same section
        current_units: list[str] = []
        current_tokens = 0
        prefix_tokens = estimate_tokens(header_prefix)

        def _emit(unit_list: list[str]) -> None:
            nonlocal chunk_idx
            body_text = "\n".join(unit_list).strip()
            if not body_text:
                return
            full_text = f"{header_prefix}\n{body_text}" if header_prefix else body_text
            chash = hashlib.sha256(
                f"{doc.document_id}:{section.heading}:{full_text}".encode("utf-8")
            ).hexdigest()[:32]
            if chash in seen_chunk_hashes:
                return
            seen_chunk_hashes.add(chash)
            cid = f"chunk_{hashlib.sha256(f'{doc.document_id}:{chunk_idx}:{chash}'.encode('utf-8')).hexdigest()[:16]}"
            meta = {
                "language": doc.language,
                "chunk_index": chunk_idx,
                "content_hash": chash,
                "effective_date": doc.effective_date,
                "heading_path": section.heading_path,
                **(extra_metadata or {}),
            }
            chunks.append(
                DocumentChunkRecord(
                    chunk_id=cid,
                    document_id=doc.document_id,
                    website_id=doc.website_id,
                    tenant_id=doc.tenant_id,
                    document_type=doc.document_type,
                    title=doc.title,
                    section=section.heading,
                    heading_path=list(section.heading_path),
                    chunk_index=chunk_idx,
                    content=full_text,
                    token_count=estimate_tokens(full_text),
                    source_url=doc.source_url,
                    content_hash=chash,
                    metadata=meta,
                )
            )
            chunk_idx += 1

        for unit in bounded_units:
            u_tokens = estimate_tokens(unit)
            if current_units and (prefix_tokens + current_tokens + u_tokens) > chunk_size_tokens:
                _emit(current_units)
                # Carry trailing units up to `chunk_overlap_tokens`
                overlap_units: list[str] = []
                overlap_tok = 0
                for prev in reversed(current_units):
                    pt = estimate_tokens(prev)
                    if overlap_tok + pt <= chunk_overlap_tokens:
                        overlap_units.insert(0, prev)
                        overlap_tok += pt
                    else:
                        break
                current_units = overlap_units
                current_tokens = overlap_tok

            current_units.append(unit)
            current_tokens += u_tokens

        if current_units:
            _emit(current_units)

    return chunks


def extract_and_chunk_documents(
    pages: list[CrawlPageIR],
    *,
    raw_html_by_url: dict[str, str] | None = None,
    chunk_size_tokens: int = 400,
    chunk_overlap_tokens: int = 75,
) -> DocumentBatchResult:
    """Extract policy & informational documents and produce heading-aware semantic chunks."""
    html_map = raw_html_by_url or {}
    documents: list[ExtractedDocument] = []
    all_chunks: list[DocumentChunkRecord] = []
    seen_doc_hashes: set[str] = set()
    seen_chunk_texts: set[str] = set()
    dup_docs = 0
    dup_chunks = 0
    warnings: list[str] = []

    for page in pages:
        if ProcessingTarget.RAG.value not in page.processing_targets:
            continue

        cleaned = (page.content.cleaned_text or "").strip()
        if len(cleaned) < 40 and not page.content.tables:
            continue

        doc_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:32]
        if doc_hash in seen_doc_hashes:
            dup_docs += 1
            continue
        seen_doc_hashes.add(doc_hash)

        doc_id = f"doc_{hashlib.sha256(f'{page.website_id}:{page.canonical_url}'.encode('utf-8')).hexdigest()[:16]}"
        doc_type = classify_document_type(page)
        title = page.title or doc_type.replace("_", " ").title()
        effective_date = extract_effective_date(cleaned)
        raw_html = html_map.get(page.canonical_url) or html_map.get(page.url) or ""

        sections = _extract_sections_from_html(
            raw_html,
            fallback_title=title,
            fallback_text=cleaned,
            tables=page.content.tables,
        )

        doc = ExtractedDocument(
            document_id=doc_id,
            website_id=page.website_id,
            tenant_id=page.tenant_id,
            document_type=doc_type,
            title=title,
            source_url=page.url,
            canonical_url=page.canonical_url,
            language=page.metadata.language,
            effective_date=effective_date,
            content_hash=doc_hash,
            raw_text=cleaned,
            sections=sections,
        )

        doc_chunks = chunk_document_sections(
            doc,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            extra_metadata={"page_types": list(page.page_types)},
        )

        unique_doc_chunks: list[DocumentChunkRecord] = []
        for ch in doc_chunks:
            norm_key = hashlib.sha256(ch.content.lower().encode("utf-8")).hexdigest()
            if norm_key in seen_chunk_texts:
                dup_chunks += 1
                continue
            seen_chunk_texts.add(norm_key)
            unique_doc_chunks.append(ch)

        doc.chunk_count = len(unique_doc_chunks)
        documents.append(doc)
        all_chunks.extend(unique_doc_chunks)

    return DocumentBatchResult(
        documents=documents,
        chunks=all_chunks,
        duplicate_documents_skipped=dup_docs,
        duplicate_chunks_skipped=dup_chunks,
        warnings=warnings,
    )
