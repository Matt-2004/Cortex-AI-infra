"""Persistent storage and separate Document Vector Index (InMemory + PostgreSQL/pgvector)."""

from __future__ import annotations

import json
import logging
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from web_crawl.recommendation.retrieval.sparse_retriever import BM25Okapi, tokenize_multilingual

from .schemas import (
    CrawlPageIR,
    DocumentChunkRecord,
    ExtractedDocument,
    IngestionJobRecord,
    JobStatus,
    WebsiteRecord,
)

logger = logging.getLogger("cortex.ingestion.storage")

MIGRATION_PATH = Path(__file__).parent / "migrations" / "002_universal_ingestion_schema.sql"


class BaseIngestionStore(ABC):
    """Durable storage for websites, ingestion jobs, crawled pages, documents, and document chunks."""

    @abstractmethod
    def upsert_website(self, website: WebsiteRecord) -> None: ...

    @abstractmethod
    def list_tenant_websites(self, tenant_id: str) -> list[dict[str, str]]: ...

    @abstractmethod
    def get_website(self, website_id: str, *, tenant_id: str | None = None) -> WebsiteRecord | None: ...

    @abstractmethod
    def upsert_job(self, job: IngestionJobRecord) -> None: ...

    @abstractmethod
    def get_job(self, job_id: str, *, tenant_id: str | None = None) -> IngestionJobRecord | None: ...

    @abstractmethod
    def list_incomplete_jobs(self) -> list[IngestionJobRecord]: ...

    def list_incomplete_websites(self) -> list[WebsiteRecord]:
        return []

    @abstractmethod
    def upsert_pages(self, website_id: str, pages: list[CrawlPageIR]) -> None: ...

    @abstractmethod
    def get_pages_map(self, website_id: str) -> dict[str, dict[str, Any]]: ...

    @abstractmethod
    def delete_pages(self, website_id: str, canonical_urls: list[str]) -> int: ...

    @abstractmethod
    def replace_documents_and_chunks(
        self,
        *,
        website_id: str,
        tenant_id: str,
        documents: list[ExtractedDocument],
        chunks: list[DocumentChunkRecord],
        embeddings: dict[str, np.ndarray],
        prune_urls: list[str] | None = None,
    ) -> dict[str, int]: ...

    @abstractmethod
    def list_documents(self, website_id: str, *, tenant_id: str | None = None) -> list[ExtractedDocument]: ...

    @abstractmethod
    def list_chunks(self, website_id: str, *, tenant_id: str | None = None) -> list[DocumentChunkRecord]: ...

    @abstractmethod
    def tenant_chunk_overview(self, tenant_id: str, limit: int) -> list[dict[str, str]]: ...

    @abstractmethod
    def search_chunks(
        self,
        *,
        website_id: str | None,
        tenant_id: str | None = None,
        query_text: str,
        query_vector: np.ndarray | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    def record_crawl_history(self, job: IngestionJobRecord, index_version: int) -> None: ...


class InMemoryIngestionStore(BaseIngestionStore):
    """Thread-safe in-memory ingestion store + hybrid vector/BM25 document chunk index."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._websites: dict[str, WebsiteRecord] = {}
        self._jobs: dict[str, IngestionJobRecord] = {}
        self._pages: dict[str, dict[str, dict[str, Any]]] = {}  # website_id -> {canonical_url: meta}
        self._documents: dict[str, dict[str, ExtractedDocument]] = {}  # website_id -> {doc_id: doc}
        self._chunks: dict[str, dict[str, DocumentChunkRecord]] = {}  # website_id -> {chunk_id: chunk}
        self._chunk_vectors: dict[str, np.ndarray] = {}  # chunk_id -> unit float32 vector
        self._history: list[dict[str, Any]] = []

    def upsert_website(self, website: WebsiteRecord) -> None:
        with self._lock:
            self._websites[website.website_id] = website.model_copy(deep=True)

    def list_tenant_websites(self, tenant_id: str) -> list[dict[str, str]]:
        with self._lock:
            sites = sorted((s for s in self._websites.values() if s.tenant_id == tenant_id),
                           key=lambda s: s.website_id)
            return [{"website_id": s.website_id, "root_url": s.root_url, "status": s.status.value}
                    for s in sites]

    def get_website(self, website_id: str, *, tenant_id: str | None = None) -> WebsiteRecord | None:
        with self._lock:
            rec = self._websites.get(website_id)
            if rec is None:
                return None
            if tenant_id is not None and rec.tenant_id != tenant_id:
                return None
            return rec.model_copy(deep=True)

    def upsert_job(self, job: IngestionJobRecord) -> None:
        with self._lock:
            self._jobs[job.job_id] = job.model_copy(deep=True)

    def get_job(self, job_id: str, *, tenant_id: str | None = None) -> IngestionJobRecord | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            if tenant_id is not None and rec.tenant_id != tenant_id:
                return None
            return rec.model_copy(deep=True)

    def list_incomplete_jobs(self) -> list[IngestionJobRecord]:
        terminal = {
            JobStatus.READY,
            JobStatus.PARTIALLY_READY,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        }
        with self._lock:
            return [j.model_copy(deep=True) for j in self._jobs.values() if j.status not in terminal]

    def list_incomplete_websites(self) -> list[WebsiteRecord]:
        terminal = {
            JobStatus.READY,
            JobStatus.PARTIALLY_READY,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        }
        with self._lock:
            return [w.model_copy(deep=True) for w in self._websites.values() if w.status not in terminal]

    def upsert_pages(self, website_id: str, pages: list[CrawlPageIR]) -> None:
        with self._lock:
            bucket = self._pages.setdefault(website_id, {})
            for page in pages:
                bucket[page.canonical_url] = {
                    "page_id": page.page_id,
                    "url": page.url,
                    "canonical_url": page.canonical_url,
                    "title": page.title,
                    "page_types": list(page.page_types),
                    "processing_targets": list(page.processing_targets),
                    "status_code": page.metadata.status_code,
                    "crawl_status": page.metadata.crawl_status,
                    "content_hash": page.metadata.content_hash,
                    "etag": page.metadata.etag,
                    "last_modified": page.metadata.last_modified,
                    "language": page.metadata.language,
                }

    def get_pages_map(self, website_id: str) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._pages.get(website_id, {}).items()}

    def delete_pages(self, website_id: str, canonical_urls: list[str]) -> int:
        with self._lock:
            bucket = self._pages.get(website_id, {})
            removed = 0
            for u in canonical_urls:
                if u in bucket:
                    bucket.pop(u, None)
                    removed += 1
            return removed

    def replace_documents_and_chunks(
        self,
        *,
        website_id: str,
        tenant_id: str,
        documents: list[ExtractedDocument],
        chunks: list[DocumentChunkRecord],
        embeddings: dict[str, np.ndarray],
        prune_urls: list[str] | None = None,
    ) -> dict[str, int]:
        with self._lock:
            doc_bucket = self._documents.setdefault(website_id, {})
            chunk_bucket = self._chunks.setdefault(website_id, {})

            # Remove chunks belonging to documents being updated or explicitly pruned (confirmed 404/410)
            prune_url_set = set(prune_urls or [])
            updated_doc_ids = {d.document_id for d in documents}
            pruned_doc_ids = {
                d.document_id for d in doc_bucket.values() if d.canonical_url in prune_url_set
            }
            drop_doc_ids = updated_doc_ids | pruned_doc_ids

            for did in pruned_doc_ids:
                doc_bucket.pop(did, None)
            for cid in [c.chunk_id for c in chunk_bucket.values() if c.document_id in drop_doc_ids]:
                chunk_bucket.pop(cid, None)
                self._chunk_vectors.pop(cid, None)

            for d in documents:
                doc_bucket[d.document_id] = d.model_copy(deep=True)
            for ch in chunks:
                chunk_bucket[ch.chunk_id] = ch.model_copy(deep=True)
                vec = embeddings.get(ch.chunk_id)
                if vec is not None:
                    self._chunk_vectors[ch.chunk_id] = np.asarray(vec, dtype=np.float32)

            return {
                "documents_total": len(doc_bucket),
                "chunks_total": len(chunk_bucket),
                "documents_pruned": len(pruned_doc_ids),
            }

    def list_documents(self, website_id: str, *, tenant_id: str | None = None) -> list[ExtractedDocument]:
        with self._lock:
            docs = list(self._documents.get(website_id, {}).values())
            if tenant_id is not None:
                docs = [d for d in docs if d.tenant_id == tenant_id]
            return [d.model_copy(deep=True) for d in docs]

    def list_chunks(self, website_id: str, *, tenant_id: str | None = None) -> list[DocumentChunkRecord]:
        with self._lock:
            chunks = list(self._chunks.get(website_id, {}).values())
            if tenant_id is not None:
                chunks = [c for c in chunks if c.tenant_id == tenant_id]
            return [c.model_copy(deep=True) for c in chunks]

    def tenant_chunk_overview(self, tenant_id: str, limit: int) -> list[dict[str, str]]:
        subjects = {}
        with self._lock:
            for bucket in self._chunks.values():
                for chunk in bucket.values():
                    if chunk.tenant_id == tenant_id:
                        subjects.setdefault(chunk.document_id, {"title": chunk.title, "text": chunk.content})
                        if len(subjects) >= limit:
                            return list(subjects.values())
        return list(subjects.values())

    def search_chunks(
        self,
        *,
        website_id: str | None,
        tenant_id: str | None = None,
        query_text: str,
        query_vector: np.ndarray | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        if website_id is None:
            if not tenant_id:
                raise ValueError("An organization is required for cross-website search")
            with self._lock:
                chunks = [chunk for bucket in self._chunks.values()
                          for chunk in bucket.values() if chunk.tenant_id == tenant_id]
        else:
            chunks = self.list_chunks(website_id, tenant_id=tenant_id)
        if not chunks:
            return []

        # Dense cosine similarity
        dense_ranks: dict[str, tuple[int, float]] = {}
        if query_vector is not None:
            q_vec = np.asarray(query_vector, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm > 0:
                q_vec = q_vec / q_norm
            dense_scores: list[tuple[str, float]] = []
            with self._lock:
                for ch in chunks:
                    vec = self._chunk_vectors.get(ch.chunk_id)
                    if vec is not None and vec.shape == q_vec.shape:
                        dense_scores.append((ch.chunk_id, float(np.dot(vec, q_vec))))
            dense_scores.sort(key=lambda x: x[1], reverse=True)
            for rank, (cid, score) in enumerate(dense_scores[:25], 1):
                dense_ranks[cid] = (rank, score)

        # Sparse BM25 keyword search
        sparse_ranks: dict[str, tuple[int, float]] = {}
        q_tokens = tokenize_multilingual(query_text)
        if q_tokens:
            corpus = [tokenize_multilingual(f"{c.title} {c.section} {c.content}") for c in chunks]
            bm25 = BM25Okapi(corpus)
            raw_scores = bm25.get_scores(q_tokens)
            q_set = set(q_tokens)
            scored: list[tuple[str, float]] = []
            for idx, sc in enumerate(raw_scores):
                val = float(sc)
                if val <= 0.0 and len(chunks) <= 4:
                    overlap = len(q_set & set(corpus[idx]))
                    if overlap > 0:
                        val = overlap / len(q_set)
                if val > 0.0:
                    scored.append((chunks[idx].chunk_id, val))
            scored.sort(key=lambda x: x[1], reverse=True)
            for rank, (cid, score) in enumerate(scored[:25], 1):
                sparse_ranks[cid] = (rank, score)

        # Reciprocal Rank Fusion (RRF)
        chunk_by_id = {c.chunk_id: c for c in chunks}
        candidate_ids = set(dense_ranks.keys()) | set(sparse_ranks.keys())
        fused: list[dict[str, Any]] = []
        rrf_k = 60
        for cid in candidate_ids:
            d_rank, d_score = dense_ranks.get(cid, (None, None))
            s_rank, s_score = sparse_ranks.get(cid, (None, None))
            rrf = (1.0 / (rrf_k + d_rank) if d_rank else 0.0) + (
                1.0 / (rrf_k + s_rank) if s_rank else 0.0
            )
            ch = chunk_by_id[cid]
            fused.append(
                {
                    "chunk_id": ch.chunk_id,
                    "document_id": ch.document_id,
                    "website_id": ch.website_id,
                    "document_type": ch.document_type,
                    "title": ch.title,
                    "section": ch.section,
                    "source_url": ch.source_url,
                    "content": ch.content,
                    "rrf": round(rrf, 5),
                    "dense": round(d_score, 4) if d_score is not None else None,
                    "sparse": round(s_score, 4) if s_score is not None else None,
                    "metadata": ch.metadata,
                }
            )
        fused.sort(key=lambda x: x["rrf"], reverse=True)
        return fused[:top_k]

    def record_crawl_history(self, job: IngestionJobRecord, index_version: int) -> None:
        with self._lock:
            self._history.append(
                {
                    "website_id": job.website_id,
                    "tenant_id": job.tenant_id,
                    "job_id": job.job_id,
                    "index_version": index_version,
                    "is_refresh": job.is_refresh,
                    "status": job.status.value,
                    "statistics": job.statistics.model_dump(mode="json"),
                }
            )


class PostgresIngestionStore(BaseIngestionStore):
    """PostgreSQL + JSONB + pgvector store for websites, jobs, pages, documents, and chunk index."""

    def __init__(self, dsn: str, *, embedding_dim: int = 512) -> None:
        self.dsn = dsn
        self.embedding_dim = int(embedding_dim)

    def _connect(self):
        from web_crawl.recommendation.storage.pg_driver import connect_pg

        return connect_pg(self.dsn)

    def run_migrations(self) -> None:
        from web_crawl.recommendation.storage.pg_driver import split_sql_statements

        sql = MIGRATION_PATH.read_text(encoding="utf-8")
        if self.embedding_dim != 512:
            sql = sql.replace("vector(512)", f"vector({self.embedding_dim})")
        with self._connect() as conn, conn.cursor() as cur:
            for stmt in split_sql_statements(sql):
                cur.execute(stmt)
            conn.commit()

    def upsert_website(self, website: WebsiteRecord) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ing_websites (
                    website_id, tenant_id, root_url, canonical_root_url, domain, language,
                    status, index_version, entity_index_version, document_index_version,
                    latest_job_id, statistics, capabilities, warnings, errors, created_at, updated_at
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb,%s::timestamptz,%s::timestamptz)
                ON CONFLICT (website_id) DO UPDATE SET
                    language = EXCLUDED.language,
                    status = EXCLUDED.status,
                    index_version = EXCLUDED.index_version,
                    entity_index_version = EXCLUDED.entity_index_version,
                    document_index_version = EXCLUDED.document_index_version,
                    latest_job_id = EXCLUDED.latest_job_id,
                    statistics = EXCLUDED.statistics,
                    capabilities = EXCLUDED.capabilities,
                    warnings = EXCLUDED.warnings,
                    errors = EXCLUDED.errors,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    website.website_id,
                    website.tenant_id,
                    website.root_url,
                    website.canonical_root_url,
                    website.domain,
                    website.language,
                    website.status.value,
                    website.index_version,
                    website.entity_index_version,
                    website.document_index_version,
                    website.latest_job_id,
                    website.statistics.model_dump_json(),
                    website.capabilities.model_dump_json(),
                    json.dumps(website.warnings, ensure_ascii=False),
                    json.dumps(website.errors, ensure_ascii=False),
                    website.created_at,
                    website.updated_at,
                ),
            )
            conn.commit()

    def list_tenant_websites(self, tenant_id: str) -> list[dict[str, str]]:
        with self._connect() as conn, conn.cursor() as cur:
            # Document-only installations may predate the optional website tables.
            cur.execute("SELECT to_regclass('ing_websites')")
            if cur.fetchone()[0] is None:
                return []
            cur.execute("""
                SELECT website_id, root_url, status FROM ing_websites
                WHERE tenant_id = %s ORDER BY website_id
                """, (tenant_id,))
            return [{"website_id": site, "root_url": url, "status": status}
                    for site, url, status in cur.fetchall()]

    @staticmethod
    def _row_to_website(row: tuple[Any, ...]) -> WebsiteRecord:
        return WebsiteRecord.model_validate(
            {
                "website_id": row[0],
                "tenant_id": row[1],
                "root_url": row[2],
                "canonical_root_url": row[3],
                "domain": row[4],
                "language": row[5],
                "status": row[6],
                "index_version": row[7],
                "entity_index_version": row[8],
                "document_index_version": row[9],
                "latest_job_id": row[10],
                "statistics": row[11] or {},
                "capabilities": row[12] or {},
                "warnings": row[13] or [],
                "errors": row[14] or [],
                "created_at": row[15].isoformat() if hasattr(row[15], "isoformat") else str(row[15]),
                "updated_at": row[16].isoformat() if hasattr(row[16], "isoformat") else str(row[16]),
            }
        )

    def get_website(self, website_id: str, *, tenant_id: str | None = None) -> WebsiteRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            if tenant_id is not None:
                cur.execute(
                    """
                    SELECT website_id, tenant_id, root_url, canonical_root_url, domain, language,
                           status, index_version, entity_index_version, document_index_version,
                           latest_job_id, statistics, capabilities, warnings, errors, created_at, updated_at
                    FROM ing_websites WHERE website_id = %s AND tenant_id = %s
                    """,
                    (website_id, tenant_id),
                )
            else:
                cur.execute(
                    """
                    SELECT website_id, tenant_id, root_url, canonical_root_url, domain, language,
                           status, index_version, entity_index_version, document_index_version,
                           latest_job_id, statistics, capabilities, warnings, errors, created_at, updated_at
                    FROM ing_websites WHERE website_id = %s
                    """,
                    (website_id,),
                )
            row = cur.fetchone()
            if not row:
                return None
            return self._row_to_website(row)

    def list_incomplete_websites(self) -> list[WebsiteRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT website_id, tenant_id, root_url, canonical_root_url, domain, language,
                       status, index_version, entity_index_version, document_index_version,
                       latest_job_id, statistics, capabilities, warnings, errors, created_at, updated_at
                FROM ing_websites
                WHERE status NOT IN ('ready', 'partially_ready', 'failed', 'cancelled')
                """
            )
            return [self._row_to_website(r) for r in cur.fetchall()]

    def upsert_job(self, job: IngestionJobRecord) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ing_jobs (
                    job_id, website_id, tenant_id, url, status, is_refresh,
                    options, statistics, warnings, errors, created_at, started_at, completed_at, updated_at
                ) VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb,%s::timestamptz,%s::timestamptz,%s::timestamptz,%s::timestamptz)
                ON CONFLICT (job_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    statistics = EXCLUDED.statistics,
                    warnings = EXCLUDED.warnings,
                    errors = EXCLUDED.errors,
                    started_at = EXCLUDED.started_at,
                    completed_at = EXCLUDED.completed_at,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    job.job_id,
                    job.website_id,
                    job.tenant_id,
                    job.url,
                    job.status.value,
                    job.is_refresh,
                    job.options.model_dump_json(),
                    job.statistics.model_dump_json(),
                    json.dumps(job.warnings, ensure_ascii=False),
                    json.dumps(job.errors, ensure_ascii=False),
                    job.created_at,
                    job.started_at,
                    job.completed_at,
                    job.updated_at,
                ),
            )
            conn.commit()

    def get_job(self, job_id: str, *, tenant_id: str | None = None) -> IngestionJobRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            if tenant_id is not None:
                cur.execute(
                    """
                    SELECT job_id, website_id, tenant_id, url, status, is_refresh,
                           options, statistics, warnings, errors, created_at, started_at, completed_at, updated_at
                    FROM ing_jobs WHERE job_id = %s AND tenant_id = %s
                    """,
                    (job_id, tenant_id),
                )
            else:
                cur.execute(
                    """
                    SELECT job_id, website_id, tenant_id, url, status, is_refresh,
                           options, statistics, warnings, errors, created_at, started_at, completed_at, updated_at
                    FROM ing_jobs WHERE job_id = %s
                    """,
                    (job_id,),
                )
            row = cur.fetchone()
            if not row:
                return None
            return self._row_to_job(row)

    def _row_to_job(self, row: tuple[Any, ...]) -> IngestionJobRecord:
        return IngestionJobRecord.model_validate(
            {
                "job_id": row[0],
                "website_id": row[1],
                "tenant_id": row[2],
                "url": row[3],
                "status": row[4],
                "is_refresh": row[5],
                "options": row[6] or {},
                "statistics": row[7] or {},
                "warnings": row[8] or [],
                "errors": row[9] or [],
                "created_at": row[10].isoformat() if hasattr(row[10], "isoformat") else str(row[10]),
                "started_at": row[11].isoformat() if row[11] and hasattr(row[11], "isoformat") else row[11],
                "completed_at": row[12].isoformat() if row[12] and hasattr(row[12], "isoformat") else row[12],
                "updated_at": row[13].isoformat() if hasattr(row[13], "isoformat") else str(row[13]),
            }
        )

    def list_incomplete_jobs(self) -> list[IngestionJobRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT job_id, website_id, tenant_id, url, status, is_refresh,
                       options, statistics, warnings, errors, created_at, started_at, completed_at, updated_at
                FROM ing_jobs
                WHERE status NOT IN ('ready', 'partially_ready', 'failed', 'cancelled')
                """
            )
            return [self._row_to_job(r) for r in cur.fetchall()]

    def upsert_pages(self, website_id: str, pages: list[CrawlPageIR]) -> None:
        if not pages:
            return
        with self._connect() as conn, conn.cursor() as cur:
            for p in pages:
                cur.execute(
                    """
                    INSERT INTO ing_pages (
                        page_id, website_id, tenant_id, url, canonical_url, title,
                        page_types, processing_targets, classification_confidence,
                        status_code, crawl_status, language, content_hash, etag, last_modified,
                        extraction_version, metadata, last_crawled_at
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,NOW())
                    ON CONFLICT (website_id, canonical_url) DO UPDATE SET
                        title = EXCLUDED.title,
                        page_types = EXCLUDED.page_types,
                        processing_targets = EXCLUDED.processing_targets,
                        classification_confidence = EXCLUDED.classification_confidence,
                        status_code = EXCLUDED.status_code,
                        crawl_status = EXCLUDED.crawl_status,
                        language = EXCLUDED.language,
                        content_hash = EXCLUDED.content_hash,
                        etag = EXCLUDED.etag,
                        last_modified = EXCLUDED.last_modified,
                        extraction_version = EXCLUDED.extraction_version,
                        metadata = EXCLUDED.metadata,
                        last_crawled_at = NOW()
                    """,
                    (
                        p.page_id,
                        website_id,
                        p.tenant_id,
                        p.url,
                        p.canonical_url,
                        p.title,
                        json.dumps(p.page_types),
                        json.dumps(p.processing_targets),
                        p.classification_confidence,
                        p.metadata.status_code,
                        p.metadata.crawl_status,
                        p.metadata.language,
                        p.metadata.content_hash,
                        p.metadata.etag,
                        p.metadata.last_modified,
                        p.metadata.extraction_version,
                        json.dumps(p.metadata.page_metadata, ensure_ascii=False),
                    ),
                )
            conn.commit()

    def get_pages_map(self, website_id: str) -> dict[str, dict[str, Any]]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT page_id, url, canonical_url, title, page_types, processing_targets,
                       status_code, crawl_status, content_hash, etag, last_modified, language
                FROM ing_pages WHERE website_id = %s
                """,
                (website_id,),
            )
            return {
                r[2]: {
                    "page_id": r[0],
                    "url": r[1],
                    "canonical_url": r[2],
                    "title": r[3],
                    "page_types": r[4] or [],
                    "processing_targets": r[5] or [],
                    "status_code": r[6],
                    "crawl_status": r[7],
                    "content_hash": r[8],
                    "etag": r[9],
                    "last_modified": r[10],
                    "language": r[11],
                }
                for r in cur.fetchall()
            }

    def delete_pages(self, website_id: str, canonical_urls: list[str]) -> int:
        if not canonical_urls:
            return 0
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM ing_pages WHERE website_id = %s AND canonical_url = ANY(%s::text[])",
                (website_id, canonical_urls),
            )
            removed = cur.rowcount or 0
            conn.commit()
            return removed

    def replace_documents_and_chunks(
        self,
        *,
        website_id: str,
        tenant_id: str,
        documents: list[ExtractedDocument],
        chunks: list[DocumentChunkRecord],
        embeddings: dict[str, np.ndarray],
        prune_urls: list[str] | None = None,
    ) -> dict[str, int]:
        with self._connect() as conn, conn.cursor() as cur:
            pruned_docs = 0
            if prune_urls:
                cur.execute(
                    "DELETE FROM ing_documents WHERE website_id = %s AND canonical_url = ANY(%s::text[])",
                    (website_id, prune_urls),
                )
                pruned_docs = cur.rowcount or 0

            for doc in documents:
                cur.execute(
                    """
                    INSERT INTO ing_documents (
                        document_id, website_id, tenant_id, document_type, title, source_url,
                        canonical_url, language, effective_date, content_hash, raw_text, sections,
                        chunk_count, last_updated
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s::timestamptz)
                    ON CONFLICT (document_id) DO UPDATE SET
                        document_type = EXCLUDED.document_type,
                        title = EXCLUDED.title,
                        language = EXCLUDED.language,
                        effective_date = EXCLUDED.effective_date,
                        content_hash = EXCLUDED.content_hash,
                        raw_text = EXCLUDED.raw_text,
                        sections = EXCLUDED.sections,
                        chunk_count = EXCLUDED.chunk_count,
                        last_updated = EXCLUDED.last_updated
                    """,
                    (
                        doc.document_id,
                        website_id,
                        tenant_id,
                        doc.document_type,
                        doc.title,
                        doc.source_url,
                        doc.canonical_url,
                        doc.language,
                        doc.effective_date,
                        doc.content_hash,
                        doc.raw_text,
                        json.dumps([s.model_dump(mode="json") for s in doc.sections], ensure_ascii=False),
                        doc.chunk_count,
                        doc.last_updated,
                    ),
                )
                cur.execute("DELETE FROM ing_document_chunks WHERE document_id = %s", (doc.document_id,))

            from web_crawl.recommendation.storage.pg_driver import format_pgvector

            for ch in chunks:
                vec = format_pgvector(embeddings.get(ch.chunk_id))
                cur.execute(
                    """
                    INSERT INTO ing_document_chunks (
                        chunk_id, document_id, website_id, tenant_id, document_type, title,
                        section, heading_path, chunk_index, content, token_count, source_url,
                        content_hash, embedding, embedding_model_version, metadata
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s::vector,%s,%s::jsonb)
                    """,
                    (
                        ch.chunk_id,
                        ch.document_id,
                        website_id,
                        tenant_id,
                        ch.document_type,
                        ch.title,
                        ch.section,
                        json.dumps(ch.heading_path, ensure_ascii=False),
                        ch.chunk_index,
                        ch.content,
                        ch.token_count,
                        ch.source_url,
                        ch.content_hash,
                        vec,
                        ch.embedding_model_version,
                        json.dumps(ch.metadata, ensure_ascii=False),
                    ),
                )

            cur.execute("SELECT COUNT(*) FROM ing_documents WHERE website_id = %s", (website_id,))
            docs_total = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM ing_document_chunks WHERE website_id = %s", (website_id,))
            chunks_total = int(cur.fetchone()[0])
            conn.commit()
            return {
                "documents_total": docs_total,
                "chunks_total": chunks_total,
                "documents_pruned": pruned_docs,
            }

    def list_documents(self, website_id: str, *, tenant_id: str | None = None) -> list[ExtractedDocument]:
        with self._connect() as conn, conn.cursor() as cur:
            if tenant_id is not None:
                cur.execute(
                    """
                    SELECT document_id, website_id, tenant_id, document_type, title, source_url,
                           canonical_url, language, effective_date, content_hash, raw_text, sections,
                           chunk_count, last_updated
                    FROM ing_documents WHERE website_id = %s AND tenant_id = %s
                    """,
                    (website_id, tenant_id),
                )
            else:
                cur.execute(
                    """
                    SELECT document_id, website_id, tenant_id, document_type, title, source_url,
                           canonical_url, language, effective_date, content_hash, raw_text, sections,
                           chunk_count, last_updated
                    FROM ing_documents WHERE website_id = %s
                    """,
                    (website_id,),
                )
            return [
                ExtractedDocument.model_validate(
                    {
                        "document_id": r[0],
                        "website_id": r[1],
                        "tenant_id": r[2],
                        "document_type": r[3],
                        "title": r[4],
                        "source_url": r[5],
                        "canonical_url": r[6],
                        "language": r[7],
                        "effective_date": r[8],
                        "content_hash": r[9],
                        "raw_text": r[10],
                        "sections": r[11] or [],
                        "chunk_count": r[12],
                        "last_updated": r[13].isoformat() if hasattr(r[13], "isoformat") else str(r[13]),
                    }
                )
                for r in cur.fetchall()
            ]

    def list_chunks(self, website_id: str, *, tenant_id: str | None = None) -> list[DocumentChunkRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            if tenant_id is not None:
                cur.execute(
                    """
                    SELECT chunk_id, document_id, website_id, tenant_id, document_type, title,
                           section, heading_path, chunk_index, content, token_count, source_url,
                           content_hash, embedding_model_version, metadata
                    FROM ing_document_chunks WHERE website_id = %s AND tenant_id = %s
                    ORDER BY document_id, chunk_index
                    """,
                    (website_id, tenant_id),
                )
            else:
                cur.execute(
                    """
                    SELECT chunk_id, document_id, website_id, tenant_id, document_type, title,
                           section, heading_path, chunk_index, content, token_count, source_url,
                           content_hash, embedding_model_version, metadata
                    FROM ing_document_chunks WHERE website_id = %s
                    ORDER BY document_id, chunk_index
                    """,
                    (website_id,),
                )
            return [
                DocumentChunkRecord.model_validate(
                    {
                        "chunk_id": r[0],
                        "document_id": r[1],
                        "website_id": r[2],
                        "tenant_id": r[3],
                        "document_type": r[4],
                        "title": r[5],
                        "section": r[6],
                        "heading_path": r[7] or [],
                        "chunk_index": r[8],
                        "content": r[9],
                        "token_count": r[10],
                        "source_url": r[11],
                        "content_hash": r[12],
                        "embedding_model_version": r[13],
                        "metadata": r[14] or {},
                    }
                )
                for r in cur.fetchall()
            ]

    def tenant_chunk_overview(self, tenant_id: str, limit: int) -> list[dict[str, str]]:
        with self._connect() as conn, conn.cursor() as cur:
            # Older document-only installations may have no website index yet.
            cur.execute("SELECT to_regclass('ing_document_chunks')")
            if cur.fetchone()[0] is None:
                return []
            cur.execute("""
                SELECT DISTINCT ON (document_id) title, content
                FROM ing_document_chunks WHERE tenant_id = %s
                ORDER BY document_id, chunk_index LIMIT %s
                """, (tenant_id, limit))
            return [{"title": title, "text": content} for title, content in cur.fetchall()]

    def search_chunks(
        self,
        *,
        website_id: str | None,
        tenant_id: str | None = None,
        query_text: str,
        query_vector: np.ndarray | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        if website_id is None:
            if not tenant_id:
                raise ValueError("An organization is required for cross-website search")
            where = "tenant_id = %s"
            base_params = [tenant_id]
        else:
            where = "website_id = %s"
            base_params = [website_id]
            if tenant_id is not None:
                where += " AND tenant_id = %s"
                base_params.append(tenant_id)

        dense_rows: list[tuple[Any, ...]] = []
        sparse_rows: list[tuple[Any, ...]] = []

        from web_crawl.recommendation.storage.pg_driver import format_pgvector

        with self._connect() as conn, conn.cursor() as cur:
            if query_vector is not None:
                q_vec_lit = format_pgvector(query_vector)
                cur.execute(
                    f"""
                    SELECT chunk_id, document_id, website_id, document_type, title, section,
                           source_url, content, metadata, 1 - (embedding <=> %s::vector) AS score
                    FROM ing_document_chunks
                    WHERE {where} AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT 25
                    """,
                    [q_vec_lit, *base_params, q_vec_lit],
                )
                dense_rows = cur.fetchall()

            if query_text.strip():
                cur.execute(
                    f"""
                    SELECT chunk_id, document_id, website_id, document_type, title, section,
                           source_url, content, metadata,
                           ts_rank_cd(fts_vector, plainto_tsquery('simple', %s)) AS score
                    FROM ing_document_chunks
                    WHERE {where} AND fts_vector @@ plainto_tsquery('simple', %s)
                    ORDER BY score DESC
                    LIMIT 25
                    """,
                    [query_text, *base_params, query_text],
                )
                sparse_rows = cur.fetchall()

        records: dict[str, dict[str, Any]] = {}
        dense_ranks: dict[str, tuple[int, float]] = {}
        sparse_ranks: dict[str, tuple[int, float]] = {}

        for rank, r in enumerate(dense_rows, 1):
            dense_ranks[r[0]] = (rank, float(r[9]))
            records[r[0]] = {
                "chunk_id": r[0],
                "document_id": r[1],
                "website_id": r[2],
                "document_type": r[3],
                "title": r[4],
                "section": r[5],
                "source_url": r[6],
                "content": r[7],
                "metadata": r[8] or {},
            }
        for rank, r in enumerate(sparse_rows, 1):
            sparse_ranks[r[0]] = (rank, float(r[9]))
            records.setdefault(
                r[0],
                {
                    "chunk_id": r[0],
                    "document_id": r[1],
                    "website_id": r[2],
                    "document_type": r[3],
                    "title": r[4],
                    "section": r[5],
                    "source_url": r[6],
                    "content": r[7],
                    "metadata": r[8] or {},
                },
            )

        fused: list[dict[str, Any]] = []
        rrf_k = 60
        for cid, rec in records.items():
            d_rank, d_score = dense_ranks.get(cid, (None, None))
            s_rank, s_score = sparse_ranks.get(cid, (None, None))
            rrf = (1.0 / (rrf_k + d_rank) if d_rank else 0.0) + (
                1.0 / (rrf_k + s_rank) if s_rank else 0.0
            )
            fused.append(
                {
                    **rec,
                    "rrf": round(rrf, 5),
                    "dense": round(d_score, 4) if d_score is not None else None,
                    "sparse": round(s_score, 4) if s_score is not None else None,
                }
            )
        fused.sort(key=lambda x: x["rrf"], reverse=True)
        return fused[:top_k]

    def record_crawl_history(self, job: IngestionJobRecord, index_version: int) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ing_crawl_history (website_id, tenant_id, job_id, index_version, is_refresh, status, statistics)
                VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb)
                """,
                (
                    job.website_id,
                    job.tenant_id,
                    job.job_id,
                    index_version,
                    job.is_refresh,
                    job.status.value,
                    job.statistics.model_dump_json(),
                ),
            )
            conn.commit()
