-- Universal Multi-Domain Recommendation System Schema Migration
-- PostgreSQL + JSONB + pgvector + Full-Text Search
-- Uses dedicated `rec_*` tables so external backend tables remain untouched.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
        CREATE EXTENSION vector;
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS rec_entity_schemas (
    entity_type       TEXT PRIMARY KEY,
    schema_org_type   TEXT,
    version           TEXT NOT NULL DEFAULT '1.0',
    aliases           TEXT[] NOT NULL DEFAULT '{}',
    attributes_spec   JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_custom         BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS rec_entities (
    id                      TEXT PRIMARY KEY,
    website_id              TEXT NOT NULL,
    entity_type             TEXT NOT NULL,
    name                    TEXT NOT NULL,
    description             TEXT,
    category                TEXT,
    tags                    TEXT[] NOT NULL DEFAULT '{}',
    attributes              JSONB NOT NULL DEFAULT '{}'::jsonb,
    relationships           JSONB NOT NULL DEFAULT '[]'::jsonb,
    semantic_text           TEXT NOT NULL,
    source_url              TEXT,
    image_urls              TEXT[] NOT NULL DEFAULT '{}',
    provenance              JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_hash            TEXT NOT NULL,
    schema_version          TEXT NOT NULL DEFAULT '1.0',
    embedding               vector(512),
    embedding_model_name    TEXT,
    embedding_model_version TEXT,
    fts_vector              tsvector GENERATED ALWAYS AS (
                                to_tsvector(
                                    'simple',
                                    coalesce(name, '') || ' ' ||
                                    coalesce(category, '') || ' ' ||
                                    coalesce(semantic_text, '')
                                )
                            ) STORED,
    last_updated            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Tenant / website & entity type indexes
CREATE INDEX IF NOT EXISTS idx_rec_entities_website_id
    ON rec_entities (website_id);

CREATE INDEX IF NOT EXISTS idx_rec_entities_website_type
    ON rec_entities (website_id, entity_type);

CREATE INDEX IF NOT EXISTS idx_rec_entities_model_version
    ON rec_entities (website_id, embedding_model_version);

-- Dynamic JSONB attribute & tags indexes
CREATE INDEX IF NOT EXISTS idx_rec_entities_attributes_gin
    ON rec_entities USING GIN (attributes jsonb_path_ops);

CREATE INDEX IF NOT EXISTS idx_rec_entities_tags_gin
    ON rec_entities USING GIN (tags);

-- Full-text search index (sparse retrieval)
CREATE INDEX IF NOT EXISTS idx_rec_entities_fts_gin
    ON rec_entities USING GIN (fts_vector);

-- pgvector HNSW cosine similarity index (dense retrieval)
CREATE INDEX IF NOT EXISTS idx_rec_entities_embedding_hnsw
    ON rec_entities USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- User interaction & explicit recommendation feedback log
CREATE TABLE IF NOT EXISTS rec_feedback_events (
    event_id        TEXT PRIMARY KEY,
    website_id      TEXT NOT NULL,
    session_id      TEXT,
    query           TEXT NOT NULL,
    entity_id       TEXT NOT NULL REFERENCES rec_entities(id) ON DELETE CASCADE,
    feedback_type   TEXT NOT NULL,
    rating_value    DOUBLE PRECISION,
    rank_position   INTEGER,
    dwell_time_s    DOUBLE PRECISION,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rec_feedback_website_created
    ON rec_feedback_events (website_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_rec_feedback_entity
    ON rec_feedback_events (entity_id, feedback_type);
