-- Local-only initialization script for the pgvector Docker container.
-- Runs automatically on first startup of `pgvector` in docker-compose.local.yaml.
-- Never run this against shared/production databases (EF Core migrations own the production schema).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS public.organizations (
    id uuid PRIMARY KEY,
    name text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS public.documents (
    id uuid PRIMARY KEY,
    organization_id uuid NOT NULL REFERENCES public.organizations(id) ON DELETE CASCADE,
    file_name text NOT NULL,
    content_type text NOT NULL DEFAULT 'application/pdf',
    size_bytes bigint NOT NULL DEFAULT 0,
    s3_key text,
    status text NOT NULL DEFAULT 'Ready',
    chunk_count int4,
    error text,
    queued_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS public.document_chunks (
    id uuid PRIMARY KEY,
    document_id uuid NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    organization_id uuid NOT NULL REFERENCES public.organizations(id) ON DELETE CASCADE,
    chunk_index int4 NOT NULL,
    content text NOT NULL,
    context text NULL,
    embedding vector NULL,
    token_count int4 NULL,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_document_chunks_doc_idx UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS ix_document_chunks_organization_id
    ON public.document_chunks (organization_id);

CREATE INDEX IF NOT EXISTS ix_document_chunks_content_tsv
    ON public.document_chunks USING gin (to_tsvector('english', content));

-- Raw uploaded file storage (bytea) for local development in pgvector
CREATE TABLE IF NOT EXISTS public.local_files (
    document_id uuid PRIMARY KEY REFERENCES public.documents(id) ON DELETE CASCADE,
    organization_id uuid NOT NULL REFERENCES public.organizations(id) ON DELETE CASCADE,
    file_name text NOT NULL,
    content_type text NOT NULL,
    size_bytes bigint NOT NULL,
    data bytea NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_local_files_organization_id
    ON public.local_files (organization_id);

-- Seed a local test organization and document so POST /documents/{document_id}
-- and POST /policy/stream can be tested right away without running the .NET backend.
INSERT INTO public.organizations (id, name)
VALUES ('00000000-0000-0000-0000-000000000001', 'Local Test Organization')
ON CONFLICT (id) DO NOTHING;

INSERT INTO public.documents (id, organization_id, file_name, content_type, status)
VALUES (
    '00000000-0000-0000-0000-000000000002',
    '00000000-0000-0000-0000-000000000001',
    'ecommerce_policies.pdf',
    'application/pdf',
    'Ready'
)
ON CONFLICT (id) DO NOTHING;
