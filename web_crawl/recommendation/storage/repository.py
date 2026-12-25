"""Entity, vector, schema, and feedback storage repositories (InMemory + PostgreSQL/pgvector)."""

from __future__ import annotations

import json
import logging
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from web_crawl.recommendation.config import StorageConfig
from web_crawl.recommendation.schemas.entity import UniversalEntity
from web_crawl.recommendation.schemas.response import FeedbackEvent
from web_crawl.recommendation.storage.vector_store import InMemoryVectorStore

logger = logging.getLogger("recommendation.storage")

MIGRATION_PATH = Path(__file__).parent / "migrations" / "001_initial_recommendation_schema.sql"


def _parse_pgvector_text(val: Any) -> np.ndarray | None:
    """Parse a pgvector text literal (`'[0.1,0.2,...]'`) or sequence into float32 1-D array."""
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        return val.astype(np.float32, copy=False).reshape(-1)
    if isinstance(val, (list, tuple)):
        return np.asarray(val, dtype=np.float32).reshape(-1)
    if isinstance(val, str):
        cleaned = val.strip().strip("[]")
        if not cleaned:
            return None
        vec = np.fromstring(cleaned, sep=",", dtype=np.float32)
        return vec if vec.size > 0 else None
    return None


class BaseRecommendationRepository(ABC):
    """Abstract storage interface ensuring website/tenant isolation and parameterized access."""

    @abstractmethod
    def upsert_entities(
        self,
        entities: list[UniversalEntity],
        *,
        embeddings: dict[str, np.ndarray] | None = None,
        model_name: str = "",
        model_version: str = "",
        prune_missing_for_website: str | None = None,
    ) -> dict[str, int]:
        """Insert or update entities and return counts: inserted, updated, unchanged, removed."""

    @abstractmethod
    def get_entity(self, entity_id: str, *, website_id: str | None = None) -> UniversalEntity | None:
        pass

    @abstractmethod
    def list_entities(
        self,
        *,
        website_id: str | None = None,
        entity_type: str | None = None,
    ) -> list[UniversalEntity]:
        pass

    def list_entities_with_vectors(
        self,
        *,
        website_id: str | None = None,
        entity_type: str | None = None,
        model_version: str | None = None,
        max_rows: int = 2000,
    ) -> tuple[list[UniversalEntity], dict[str, np.ndarray]] | None:
        """Fetch entities and their embeddings in a single round-trip when catalog <= max_rows.

        Returns None when unsupported or when catalog exceeds max_rows, signaling the caller
        to fall back to separate list_entities + vector_search calls.
        """
        return None

    @abstractmethod
    def delete_entity(self, entity_id: str, *, website_id: str | None = None) -> bool:
        pass

    @abstractmethod
    def delete_website(self, website_id: str) -> int:
        pass

    @abstractmethod
    def vector_search(
        self,
        query_vector: np.ndarray,
        *,
        allowed_ids: set[str] | None = None,
        website_id: str | None = None,
        model_version: str | None = None,
        top_k: int = 50,
    ) -> list[tuple[str, float]]:
        pass

    @abstractmethod
    def get_entity_hashes(self, website_id: str) -> dict[str, tuple[str, str | None]]:
        """Return {entity_id: (content_hash, embedding_model_version)} for incremental updates."""

    @abstractmethod
    def save_feedback(self, event: FeedbackEvent) -> FeedbackEvent:
        pass

    @abstractmethod
    def list_feedback(self, *, website_id: str | None = None) -> list[FeedbackEvent]:
        pass


class InMemoryRepository(BaseRecommendationRepository):
    """Fast, thread-safe in-memory repository with NumPy vector store for local runs and testing."""

    def __init__(self) -> None:
        self._entities: dict[str, UniversalEntity] = {}
        self._vectors = InMemoryVectorStore()
        self._feedback: list[FeedbackEvent] = []

    def get_entity_hashes(self, website_id: str) -> dict[str, tuple[str, str | None]]:
        out: dict[str, tuple[str, str | None]] = {}
        for eid, ent in self._entities.items():
            if ent.website_id == website_id:
                vec_rec = self._vectors.get(eid)
                out[eid] = (ent.content_hash or "", vec_rec.model_version if vec_rec else None)
        return out

    def upsert_entities(
        self,
        entities: list[UniversalEntity],
        *,
        embeddings: dict[str, np.ndarray] | None = None,
        model_name: str = "",
        model_version: str = "",
        prune_missing_for_website: str | None = None,
    ) -> dict[str, int]:
        counts = {"inserted": 0, "updated": 0, "unchanged": 0, "removed": 0}
        incoming_ids: set[str] = set()

        for ent in entities:
            incoming_ids.add(ent.id)
            prev = self._entities.get(ent.id)
            if prev is None:
                counts["inserted"] += 1
            elif prev.content_hash == ent.content_hash:
                counts["unchanged"] += 1
            else:
                counts["updated"] += 1

            self._entities[ent.id] = ent
            if embeddings and ent.id in embeddings:
                self._vectors.upsert(
                    entity_id=ent.id,
                    website_id=ent.website_id,
                    vector=embeddings[ent.id],
                    model_name=model_name,
                    model_version=model_version,
                )

        if prune_missing_for_website:
            stale = [
                eid
                for eid, ent in list(self._entities.items())
                if ent.website_id == prune_missing_for_website and eid not in incoming_ids
            ]
            for eid in stale:
                del self._entities[eid]
                self._vectors.delete(eid)
            counts["removed"] = len(stale)

        return counts

    def get_entity(self, entity_id: str, *, website_id: str | None = None) -> UniversalEntity | None:
        ent = self._entities.get(entity_id)
        if ent is None:
            return None
        if website_id is not None and ent.website_id != website_id:
            return None
        return ent

    def list_entities(
        self,
        *,
        website_id: str | None = None,
        entity_type: str | None = None,
    ) -> list[UniversalEntity]:
        results = []
        for ent in self._entities.values():
            if website_id is not None and ent.website_id != website_id:
                continue
            if entity_type is not None and ent.entity_type != entity_type:
                continue
            results.append(ent)
        return results

    def list_entities_with_vectors(
        self,
        *,
        website_id: str | None = None,
        entity_type: str | None = None,
        model_version: str | None = None,
        max_rows: int = 2000,
    ) -> tuple[list[UniversalEntity], dict[str, np.ndarray]] | None:
        results = self.list_entities(website_id=website_id, entity_type=entity_type)
        if len(results) > max_rows:
            return None
        vectors: dict[str, np.ndarray] = {}
        for ent in results:
            rec = self._vectors.get(ent.id)
            if rec is None:
                continue
            if model_version is not None and rec.model_version != model_version:
                continue
            vectors[ent.id] = rec.vector
        return results, vectors

    def delete_entity(self, entity_id: str, *, website_id: str | None = None) -> bool:
        ent = self._entities.get(entity_id)
        if ent is None:
            return False
        if website_id is not None and ent.website_id != website_id:
            return False
        del self._entities[entity_id]
        self._vectors.delete(entity_id)
        return True

    def delete_website(self, website_id: str) -> int:
        to_del = [eid for eid, ent in self._entities.items() if ent.website_id == website_id]
        for eid in to_del:
            del self._entities[eid]
            self._vectors.delete(eid)
        return len(to_del)

    def vector_search(
        self,
        query_vector: np.ndarray,
        *,
        allowed_ids: set[str] | None = None,
        website_id: str | None = None,
        model_version: str | None = None,
        top_k: int = 50,
    ) -> list[tuple[str, float]]:
        return self._vectors.search(
            query_vector,
            allowed_ids=allowed_ids,
            website_id=website_id,
            model_version=model_version,
            top_k=top_k,
        )

    def save_feedback(self, event: FeedbackEvent) -> FeedbackEvent:
        saved = event.model_copy(deep=True)
        if not saved.event_id:
            saved.event_id = f"fb_{uuid.uuid4().hex[:16]}"
        self._feedback.append(saved)
        return saved

    def list_feedback(self, *, website_id: str | None = None) -> list[FeedbackEvent]:
        if website_id is None:
            return list(self._feedback)
        return [ev for ev in self._feedback if ev.website_id == website_id]


class PostgresRepository(BaseRecommendationRepository):
    """PostgreSQL + JSONB + pgvector + FTS repository with strictly parameterized queries."""

    def __init__(self, dsn: str, embedding_dim: int = 512) -> None:
        self.dsn = dsn
        self.embedding_dim = embedding_dim

    def _connect(self):
        from web_crawl.recommendation.storage.pg_driver import connect_pg

        return connect_pg(self.dsn)

    def run_migrations(self) -> None:
        from web_crawl.recommendation.storage.pg_driver import split_sql_statements

        sql = MIGRATION_PATH.read_text(encoding="utf-8")
        if self.embedding_dim != 512:
            sql = sql.replace("vector(512)", f"vector({int(self.embedding_dim)})")
        with self._connect() as conn:
            with conn.cursor() as cur:
                for stmt in split_sql_statements(sql):
                    cur.execute(stmt)
            conn.commit()

    def get_entity_hashes(self, website_id: str) -> dict[str, tuple[str, str | None]]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, content_hash, embedding_model_version
                FROM rec_entities
                WHERE website_id = %s
                """,
                (website_id,),
            )
            return {row[0]: (row[1], row[2]) for row in cur.fetchall()}

    def upsert_entities(
        self,
        entities: list[UniversalEntity],
        *,
        embeddings: dict[str, np.ndarray] | None = None,
        model_name: str = "",
        model_version: str = "",
        prune_missing_for_website: str | None = None,
    ) -> dict[str, int]:
        counts = {"inserted": 0, "updated": 0, "unchanged": 0, "removed": 0}
        if not entities and not prune_missing_for_website:
            return counts

        existing_map: dict[str, tuple[str, str | None]] = {}
        website_ids = {e.website_id for e in entities}
        for wid in website_ids:
            existing_map.update(self.get_entity_hashes(wid))

        incoming_ids: list[str] = []
        with self._connect() as conn, conn.cursor() as cur:
            for ent in entities:
                incoming_ids.append(ent.id)
                prev = existing_map.get(ent.id)
                if prev is None:
                    counts["inserted"] += 1
                elif prev[0] == (ent.content_hash or ""):
                    counts["unchanged"] += 1
                else:
                    counts["updated"] += 1

                from web_crawl.recommendation.storage.pg_driver import format_pgvector

                vec = format_pgvector(embeddings.get(ent.id)) if (embeddings and ent.id in embeddings) else None
                cur.execute(
                    """
                    INSERT INTO rec_entities (
                        id, website_id, entity_type, name, description, category, tags,
                        attributes, relationships, semantic_text, source_url, image_urls,
                        provenance, content_hash, schema_version,
                        embedding, embedding_model_name, embedding_model_version, last_updated
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s::text[],
                        %s::jsonb, %s::jsonb, %s, %s, %s::text[],
                        %s::jsonb, %s, %s,
                        %s::vector, %s, %s, %s
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        website_id = EXCLUDED.website_id,
                        entity_type = EXCLUDED.entity_type,
                        name = EXCLUDED.name,
                        description = EXCLUDED.description,
                        category = EXCLUDED.category,
                        tags = EXCLUDED.tags,
                        attributes = EXCLUDED.attributes,
                        relationships = EXCLUDED.relationships,
                        semantic_text = EXCLUDED.semantic_text,
                        source_url = EXCLUDED.source_url,
                        image_urls = EXCLUDED.image_urls,
                        provenance = EXCLUDED.provenance,
                        content_hash = EXCLUDED.content_hash,
                        schema_version = EXCLUDED.schema_version,
                        embedding = COALESCE(EXCLUDED.embedding, rec_entities.embedding),
                        embedding_model_name = COALESCE(NULLIF(EXCLUDED.embedding_model_name, ''), rec_entities.embedding_model_name),
                        embedding_model_version = COALESCE(NULLIF(EXCLUDED.embedding_model_version, ''), rec_entities.embedding_model_version),
                        last_updated = EXCLUDED.last_updated
                    """,
                    (
                        ent.id,
                        ent.website_id,
                        ent.entity_type,
                        ent.name,
                        ent.description,
                        ent.category,
                        ent.tags,
                        json.dumps(ent.attributes, ensure_ascii=False),
                        json.dumps([r.model_dump() for r in ent.relationships], ensure_ascii=False),
                        ent.semantic_text,
                        ent.source_url,
                        ent.image_urls,
                        json.dumps(ent.provenance.model_dump(mode="json"), ensure_ascii=False),
                        ent.content_hash or "",
                        ent.schema_version,
                        vec,
                        model_name or None,
                        model_version or None,
                        ent.last_updated,
                    ),
                )

            if prune_missing_for_website:
                if incoming_ids:
                    cur.execute(
                        """
                        DELETE FROM rec_entities
                        WHERE website_id = %s AND NOT (id = ANY(%s::text[]))
                        """,
                        (prune_missing_for_website, incoming_ids),
                    )
                else:
                    cur.execute(
                        "DELETE FROM rec_entities WHERE website_id = %s",
                        (prune_missing_for_website,),
                    )
                counts["removed"] = cur.rowcount or 0
            conn.commit()
        return counts

    def _row_to_entity(self, row: tuple[Any, ...]) -> UniversalEntity:
        return UniversalEntity.model_validate(
            {
                "id": row[0],
                "website_id": row[1],
                "entity_type": row[2],
                "name": row[3],
                "description": row[4],
                "category": row[5],
                "tags": row[6] or [],
                "attributes": row[7] or {},
                "relationships": row[8] or [],
                "semantic_text": row[9] or "",
                "source_url": row[10],
                "image_urls": row[11] or [],
                "provenance": row[12] or {},
                "content_hash": row[13],
                "schema_version": row[14],
                "last_updated": row[15],
            }
        )

    def get_entity(self, entity_id: str, *, website_id: str | None = None) -> UniversalEntity | None:
        query = """
            SELECT id, website_id, entity_type, name, description, category, tags,
                   attributes, relationships, semantic_text, source_url, image_urls,
                   provenance, content_hash, schema_version, last_updated
            FROM rec_entities
            WHERE id = %s
        """
        params: list[Any] = [entity_id]
        if website_id is not None:
            query += " AND website_id = %s"
            params.append(website_id)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, params)
            row = cur.fetchone()
        return self._row_to_entity(row) if row else None

    def list_entities(
        self,
        *,
        website_id: str | None = None,
        entity_type: str | None = None,
    ) -> list[UniversalEntity]:
        clauses: list[str] = []
        params: list[Any] = []
        if website_id is not None:
            clauses.append("website_id = %s")
            params.append(website_id)
        if entity_type is not None:
            clauses.append("entity_type = %s")
            params.append(entity_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, website_id, entity_type, name, description, category, tags,
                   attributes, relationships, semantic_text, source_url, image_urls,
                   provenance, content_hash, schema_version, last_updated
            FROM rec_entities
            {where}
            ORDER BY last_updated DESC
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return [self._row_to_entity(r) for r in cur.fetchall()]

    def list_entities_with_vectors(
        self,
        *,
        website_id: str | None = None,
        entity_type: str | None = None,
        model_version: str | None = None,
        max_rows: int = 2000,
    ) -> tuple[list[UniversalEntity], dict[str, np.ndarray]] | None:
        clauses: list[str] = []
        params: list[Any] = []
        if website_id is not None:
            clauses.append("website_id = %s")
            params.append(website_id)
        if entity_type is not None:
            clauses.append("entity_type = %s")
            params.append(entity_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max_rows + 1)
        sql = f"""
            SELECT id, website_id, entity_type, name, description, category, tags,
                   attributes, relationships, semantic_text, source_url, image_urls,
                   provenance, content_hash, schema_version, last_updated,
                   embedding::text, embedding_model_version
            FROM rec_entities
            {where}
            ORDER BY last_updated DESC
            LIMIT %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        if len(rows) > max_rows:
            return None
        entities: list[UniversalEntity] = []
        vectors: dict[str, np.ndarray] = {}
        for row in rows:
            ent = self._row_to_entity(row[:16])
            entities.append(ent)
            if row[16] is not None and (model_version is None or row[17] == model_version):
                vec = _parse_pgvector_text(row[16])
                if vec is not None:
                    vectors[ent.id] = vec
        return entities, vectors

    def delete_entity(self, entity_id: str, *, website_id: str | None = None) -> bool:
        sql = "DELETE FROM rec_entities WHERE id = %s"
        params: list[Any] = [entity_id]
        if website_id is not None:
            sql += " AND website_id = %s"
            params.append(website_id)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            conn.commit()
            return (cur.rowcount or 0) > 0

    def delete_website(self, website_id: str) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM rec_entities WHERE website_id = %s", (website_id,))
            conn.commit()
            return cur.rowcount or 0

    def vector_search(
        self,
        query_vector: np.ndarray,
        *,
        allowed_ids: set[str] | None = None,
        website_id: str | None = None,
        model_version: str | None = None,
        top_k: int = 50,
    ) -> list[tuple[str, float]]:
        from web_crawl.recommendation.storage.pg_driver import format_pgvector

        q_vec_lit = format_pgvector(query_vector)
        clauses = ["embedding IS NOT NULL"]
        params: list[Any] = [q_vec_lit]
        if website_id is not None:
            clauses.append("website_id = %s")
            params.append(website_id)
        if model_version is not None:
            clauses.append("embedding_model_version = %s")
            params.append(model_version)
        if allowed_ids is not None:
            if not allowed_ids:
                return []
            clauses.append("id = ANY(%s::text[])")
            params.append(list(allowed_ids))
        params.append(q_vec_lit)
        params.append(top_k)
        sql = f"""
            SELECT id, 1 - (embedding <=> %s::vector) AS similarity
            FROM rec_entities
            WHERE {' AND '.join(clauses)}
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return [(row[0], float(row[1])) for row in cur.fetchall()]

    def fts_search(
        self,
        query_text: str,
        *,
        allowed_ids: set[str] | None = None,
        website_id: str | None = None,
        top_k: int = 50,
    ) -> list[tuple[str, float]]:
        clauses = ["fts_vector @@ plainto_tsquery('simple', %s)"]
        params: list[Any] = [query_text, query_text]
        if website_id is not None:
            clauses.append("website_id = %s")
            params.append(website_id)
        if allowed_ids is not None:
            if not allowed_ids:
                return []
            clauses.append("id = ANY(%s::text[])")
            params.append(list(allowed_ids))
        params.append(top_k)
        sql = f"""
            SELECT id, ts_rank_cd(fts_vector, plainto_tsquery('simple', %s)) AS score
            FROM rec_entities
            WHERE {' AND '.join(clauses)}
            ORDER BY score DESC
            LIMIT %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return [(row[0], float(row[1])) for row in cur.fetchall()]

    def save_feedback(self, event: FeedbackEvent) -> FeedbackEvent:
        saved = event.model_copy(deep=True)
        if not saved.event_id:
            saved.event_id = f"fb_{uuid.uuid4().hex[:16]}"
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rec_feedback_events (
                    event_id, website_id, session_id, query, entity_id,
                    feedback_type, rating_value, rank_position, dwell_time_s, metadata, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                """,
                (
                    saved.event_id,
                    saved.website_id,
                    saved.session_id,
                    saved.query,
                    saved.entity_id,
                    saved.feedback_type.value,
                    saved.rating_value,
                    saved.rank_position,
                    saved.dwell_time_s,
                    json.dumps(saved.metadata, ensure_ascii=False),
                    saved.created_at,
                ),
            )
            conn.commit()
        return saved

    def list_feedback(self, *, website_id: str | None = None) -> list[FeedbackEvent]:
        sql = """
            SELECT event_id, website_id, session_id, query, entity_id,
                   feedback_type, rating_value, rank_position, dwell_time_s, metadata, created_at
            FROM rec_feedback_events
        """
        params: list[Any] = []
        if website_id is not None:
            sql += " WHERE website_id = %s"
            params.append(website_id)
        sql += " ORDER BY created_at DESC"
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return [
                FeedbackEvent.model_validate(
                    {
                        "event_id": r[0],
                        "website_id": r[1],
                        "session_id": r[2],
                        "query": r[3],
                        "entity_id": r[4],
                        "feedback_type": r[5],
                        "rating_value": r[6],
                        "rank_position": r[7],
                        "dwell_time_s": r[8],
                        "metadata": r[9] or {},
                        "created_at": r[10],
                    }
                )
                for r in cur.fetchall()
            ]


def build_repository(config: StorageConfig) -> BaseRecommendationRepository:
    if config.backend == "postgres" and config.pg_dsn:
        return PostgresRepository(dsn=config.pg_dsn, embedding_dim=config.embedding_dim)
    return InMemoryRepository()
