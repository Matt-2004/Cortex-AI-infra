-- Universal Website Ingestion Schema Migration
-- PostgreSQL + JSONB + pgvector + Full-Text Search
-- Uses dedicated `ing_*` tables so external backend tables (`public.documents`, `public.document_chunks`,
-- `public.organizations`, `public.users`) remain completely untouched.
-- Entity vector index lives separately in `rec_entities` (001_initial_recommendation_schema.sql).

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
        CREATE EXTENSION vector;
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS ing_websites (
    website_id             TEXT PRIMARY KEY,
    tenant_id              TEXT NOT NULL DEFAULT 'default',
    root_url               TEXT NOT NULL,
    canonical_root_url     TEXT NOT NULL,
    domain                 TEXT NOT NULL,
    language               TEXT NOT NULL DEFAULT 'en',
    status                 TEXT NOT NULL DEFAULT 'pending',
    index_version          INTEGER NOT NULL DEFAULT 0,
    entity_index_version   INTEGER NOT NULL DEFAULT 0,
    document_index_version INTEGER NOT NULL DEFAULT 0,
    latest_job_id          TEXT,
    statistics             JSONB NOT NULL DEFAULT '{}'::jsonb,
    capabilities           JSONB NOT NULL DEFAULT '{}'::jsonb,
    warnings               JSONB NOT NULL DEFAULT '[]'::jsonb,
    errors                 JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ing_websites_tenant
    ON ing_websites (tenant_id, website_id);

CREATE TABLE IF NOT EXISTS ing_jobs (
    job_id       TEXT PRIMARY KEY,
    website_id   TEXT NOT NULL REFERENCES ing_websites(website_id) ON DELETE CASCADE,
    tenant_id    TEXT NOT NULL DEFAULT 'default',
    url          TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending',
    is_refresh   BOOLEAN NOT NULL DEFAULT FALSE,
    options      JSONB NOT NULL DEFAULT '{}'::jsonb,
    statistics   JSONB NOT NULL DEFAULT '{}'::jsonb,
    warnings     JSONB NOT NULL DEFAULT '[]'::jsonb,
    errors       JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at   TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ing_jobs_tenant_website
    ON ing_jobs (tenant_id, website_id, created_at DESC);

CREATE TABLE IF NOT EXISTS ing_pages (
    page_id                   TEXT PRIMARY KEY,
    website_id                TEXT NOT NULL REFERENCES ing_websites(website_id) ON DELETE CASCADE,
    tenant_id                 TEXT NOT NULL DEFAULT 'default',
    url                       TEXT NOT NULL,
    canonical_url             TEXT NOT NULL,
    title                     TEXT,
    page_types                JSONB NOT NULL DEFAULT '[]'::jsonb,
    processing_targets        JSONB NOT NULL DEFAULT '[]'::jsonb,
    classification_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    status_code               INTEGER,
    crawl_status              TEXT NOT NULL DEFAULT 'success',
    language                  TEXT NOT NULL DEFAULT 'en',
    content_hash              TEXT NOT NULL,
    etag                      TEXT,
    last_modified             TEXT,
    extraction_version        TEXT NOT NULL DEFAULT 'v1',
    metadata                  JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_crawled_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_ing_pages_website_canonical UNIQUE (website_id, canonical_url)
);

CREATE INDEX IF NOT EXISTS idx_ing_pages_website_tenant
    ON ing_pages (tenant_id, website_id);

CREATE TABLE IF NOT EXISTS ing_documents (
    document_id    TEXT PRIMARY KEY,
    website_id     TEXT NOT NULL REFERENCES ing_websites(website_id) ON DELETE CASCADE,
    tenant_id      TEXT NOT NULL DEFAULT 'default',
    document_type  TEXT NOT NULL,
    title          TEXT NOT NULL,
    source_url     TEXT NOT NULL,
    canonical_url  TEXT NOT NULL,
    language       TEXT NOT NULL DEFAULT 'en',
    effective_date TEXT,
    content_hash   TEXT NOT NULL,
    raw_text       TEXT NOT NULL,
    sections       JSONB NOT NULL DEFAULT '[]'::jsonb,
    chunk_count    INTEGER NOT NULL DEFAULT 0,
    last_updated   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_ing_documents_website_canonical UNIQUE (website_id, canonical_url)
);

CREATE INDEX IF NOT EXISTS idx_ing_documents_tenant_website
    ON ing_documents (tenant_id, website_id, document_type);

-- Separate logical Document Vector Index (independent from `rec_entities` Entity Vector Index)
CREATE TABLE IF NOT EXISTS ing_document_chunks (
    chunk_id                TEXT PRIMARY KEY,
    document_id             TEXT NOT NULL REFERENCES ing_documents(document_id) ON DELETE CASCADE,
    website_id              TEXT NOT NULL REFERENCES ing_websites(website_id) ON DELETE CASCADE,
    tenant_id               TEXT NOT NULL DEFAULT 'default',
    document_type           TEXT NOT NULL,
    title                   TEXT NOT NULL,
    section                 TEXT NOT NULL DEFAULT '',
    heading_path            JSONB NOT NULL DEFAULT '[]'::jsonb,
    chunk_index             INTEGER NOT NULL DEFAULT 0,
    content                 TEXT NOT NULL,
    token_count             INTEGER NOT NULL DEFAULT 0,
    source_url              TEXT NOT NULL,
    content_hash            TEXT NOT NULL,
    embedding               vector(512),
    embedding_model_version TEXT NOT NULL DEFAULT '',
    metadata                JSONB NOT NULL DEFAULT '{}'::jsonb,
    fts_vector              tsvector GENERATED ALWAYS AS (
                                to_tsvector(
                                    'simple',
                                    coalesce(title, '') || ' ' ||
                                    coalesce(section, '') || ' ' ||
                                    coalesce(content, '')
                                )
                            ) STORED,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ing_chunks_tenant_website
    ON ing_document_chunks (tenant_id, website_id);

CREATE INDEX IF NOT EXISTS idx_ing_chunks_document
    ON ing_document_chunks (document_id);

CREATE INDEX IF NOT EXISTS idx_ing_chunks_fts_gin
    ON ing_document_chunks USING GIN (fts_vector);

CREATE INDEX IF NOT EXISTS idx_ing_chunks_embedding_hnsw
    ON ing_document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE TABLE IF NOT EXISTS ing_crawl_history (
    id              BIGSERIAL PRIMARY KEY,
    website_id      TEXT NOT NULL REFERENCES ing_websites(website_id) ON DELETE CASCADE,
    tenant_id       TEXT NOT NULL DEFAULT 'default',
    job_id          TEXT NOT NULL,
    index_version   INTEGER NOT NULL DEFAULT 0,
    is_refresh      BOOLEAN NOT NULL DEFAULT FALSE,
    status          TEXT NOT NULL,
    statistics      JSONB NOT NULL DEFAULT '{}'::jsonb,
    recorded_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ing_crawl_history_website
    ON ing_crawl_history (tenant_id, website_id, recorded_at DESC);
