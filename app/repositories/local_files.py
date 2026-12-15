"""
local_files.py: raw file storage (`bytea`) inside local PostgreSQL/pgvector for local development ONLY.
No business rules here.

Strictly separated from production:
  - Refuses every call unless `config.LOCAL_STORAGE_ENABLED` is True (`APP_ENV=local`).
  - Refuses every call if `config.PG_HOST` points to a `.render.com` host.
  - Production uses `app/repositories/files.py` (AWS S3) and never touches this module.

RECEIVES / RETURNS
  save_file(document_id, organization_id, file_name, content_type, data) -> organization_id (str)
  mark_status(document_id, status, chunk_count=None, error=None)         -> None
  get_file(document_id, organization_id=None)                            -> dict | None
  list_files(organization_id)                                            -> [dict, ...]
  delete_file(document_id, organization_id=None)                         -> bool
"""

import uuid

from app.core import config
from app.repositories.database import pool


class LocalStorageDisabled(RuntimeError):
    pass


class MissingOrganizationError(ValueError):
    pass


class OrganizationMismatchError(PermissionError):
    pass


_schema_ready = False


def _guard_local() -> None:
    if not config.LOCAL_STORAGE_ENABLED:
        raise LocalStorageDisabled(
            "Local Postgres file storage is disabled (set APP_ENV=local for local development)."
        )
    host = (config.PG_HOST or "").strip().lower()
    if host.endswith(".render.com"):
        raise LocalStorageDisabled(
            "Refusing to use local Postgres file storage against a Render production database host."
        )


async def _ensure_schema(conn) -> None:
    """Idempotently creates local tables on an already-running local pgvector instance."""
    global _schema_ready
    if _schema_ready:
        return
    _guard_local()
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {config.ORGANIZATIONS_TABLE} (
            id uuid PRIMARY KEY,
            name text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    await conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {config.DOCUMENTS_TABLE} (
            id uuid PRIMARY KEY,
            organization_id uuid NOT NULL,
            file_name text NOT NULL,
            content_type text NOT NULL DEFAULT 'application/octet-stream',
            size_bytes bigint NOT NULL DEFAULT 0,
            s3_key text,
            status text NOT NULL DEFAULT 'Ready',
            chunk_count int4,
            error text,
            queued_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    await conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {config.CHUNKS_TABLE} (
            id uuid PRIMARY KEY,
            document_id uuid NOT NULL REFERENCES {config.DOCUMENTS_TABLE}(id) ON DELETE CASCADE,
            organization_id uuid NOT NULL,
            chunk_index int4 NOT NULL,
            content text NOT NULL,
            context text NULL,
            embedding vector NULL,
            token_count int4 NULL,
            metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_document_chunks_doc_idx UNIQUE (document_id, chunk_index)
        )
    """)
    await conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {config.LOCAL_FILES_TABLE} (
            document_id uuid PRIMARY KEY REFERENCES {config.DOCUMENTS_TABLE}(id) ON DELETE CASCADE,
            organization_id uuid NOT NULL,
            file_name text NOT NULL,
            content_type text NOT NULL,
            size_bytes bigint NOT NULL,
            data bytea NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    await conn.execute(
        f"CREATE INDEX IF NOT EXISTS ix_local_files_organization_id ON {config.LOCAL_FILES_TABLE} (organization_id)"
    )
    _schema_ready = True


async def save_file(
    document_id: str,
    organization_id: str | None,
    file_name: str,
    content_type: str,
    data: bytes,
) -> str:
    _guard_local()
    doc_uuid = uuid.UUID(document_id)
    req_org_uuid = uuid.UUID(organization_id) if organization_id else None
    size_bytes = len(data)

    async with (await pool()).acquire() as conn, conn.transaction():
        await _ensure_schema(conn)

        existing_org = await conn.fetchval(
            f"SELECT organization_id FROM {config.DOCUMENTS_TABLE} WHERE id = $1 FOR UPDATE",
            doc_uuid,
        )
        if existing_org is not None:
            if req_org_uuid is not None and existing_org != req_org_uuid:
                raise OrganizationMismatchError("document_id belongs to a different organization_id.")
            org_uuid = existing_org
            local_key = f"local://{org_uuid}/{doc_uuid}/{file_name}"
            await conn.execute(
                f"""
                UPDATE {config.DOCUMENTS_TABLE}
                SET file_name = $2,
                    content_type = $3,
                    size_bytes = $4,
                    s3_key = coalesce(s3_key, $5),
                    status = 'Processing',
                    error = NULL,
                    updated_at = now()
                WHERE id = $1
                """,
                doc_uuid,
                file_name,
                content_type,
                size_bytes,
                local_key,
            )
        else:
            if req_org_uuid is None:
                raise MissingOrganizationError(
                    "organization_id is required when creating a new local document."
                )
            org_uuid = req_org_uuid
            org_exists = await conn.fetchval(
                f"SELECT 1 FROM {config.ORGANIZATIONS_TABLE} WHERE id = $1",
                org_uuid,
            )
            if not org_exists:
                async with conn.transaction():
                    await conn.execute(
                        f"""
                        INSERT INTO {config.ORGANIZATIONS_TABLE} (id, name)
                        VALUES ($1, $2)
                        ON CONFLICT (id) DO NOTHING
                        """,
                        org_uuid,
                        f"Local Org {str(org_uuid)[:8]}",
                    )

            local_key = f"local://{org_uuid}/{doc_uuid}/{file_name}"
            await conn.execute(
                f"""
                INSERT INTO {config.DOCUMENTS_TABLE} (
                    id, organization_id, file_name, content_type, size_bytes,
                    s3_key, status, chunk_count, error, queued_at, created_at, updated_at
                )
                VALUES ($1, $2, $3, $4, $5, $6, 'Processing', 0, NULL, now(), now(), now())
                """,
                doc_uuid,
                org_uuid,
                file_name,
                content_type,
                size_bytes,
                local_key,
            )

        await conn.execute(
            f"""
            INSERT INTO {config.LOCAL_FILES_TABLE} (
                document_id, organization_id, file_name, content_type, size_bytes, data, created_at, updated_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, now(), now())
            ON CONFLICT (document_id) DO UPDATE
            SET file_name = EXCLUDED.file_name,
                content_type = EXCLUDED.content_type,
                size_bytes = EXCLUDED.size_bytes,
                data = EXCLUDED.data,
                updated_at = now()
            """,
            doc_uuid,
            org_uuid,
            file_name,
            content_type,
            size_bytes,
            data,
        )

    return str(org_uuid)


async def mark_status(
    document_id: str,
    status: str,
    chunk_count: int | None = None,
    error: str | None = None,
) -> None:
    _guard_local()
    async with (await pool()).acquire() as conn:
        await _ensure_schema(conn)
        await conn.execute(
            f"""
            UPDATE {config.DOCUMENTS_TABLE}
            SET status = $2,
                chunk_count = coalesce($3, chunk_count),
                error = $4,
                updated_at = now()
            WHERE id = $1
            """,
            uuid.UUID(document_id),
            status,
            chunk_count,
            error,
        )


async def get_file(document_id: str, organization_id: str | None = None) -> dict | None:
    _guard_local()
    async with (await pool()).acquire() as conn:
        await _ensure_schema(conn)
        if organization_id:
            row = await conn.fetchrow(
                f"""
                SELECT document_id, organization_id, file_name, content_type, size_bytes, data, created_at, updated_at
                FROM {config.LOCAL_FILES_TABLE}
                WHERE document_id = $1 AND organization_id = $2
                """,
                uuid.UUID(document_id),
                uuid.UUID(organization_id),
            )
        else:
            row = await conn.fetchrow(
                f"""
                SELECT document_id, organization_id, file_name, content_type, size_bytes, data, created_at, updated_at
                FROM {config.LOCAL_FILES_TABLE}
                WHERE document_id = $1
                """,
                uuid.UUID(document_id),
            )
    if row is None:
        return None
    return {
        "document_id": str(row["document_id"]),
        "organization_id": str(row["organization_id"]),
        "file_name": row["file_name"],
        "content_type": row["content_type"],
        "size_bytes": int(row["size_bytes"]),
        "data": bytes(row["data"]),
        "created_at": row["created_at"].isoformat(),
        "updated_at": row["updated_at"].isoformat(),
    }


async def list_files(organization_id: str) -> list[dict]:
    _guard_local()
    async with (await pool()).acquire() as conn:
        await _ensure_schema(conn)
        rows = await conn.fetch(
            f"""
            SELECT f.document_id, f.organization_id, f.file_name, f.content_type, f.size_bytes,
                   d.status, d.chunk_count, f.created_at, f.updated_at
            FROM {config.LOCAL_FILES_TABLE} f
            LEFT JOIN {config.DOCUMENTS_TABLE} d ON d.id = f.document_id
            WHERE f.organization_id = $1
            ORDER BY f.updated_at DESC
            """,
            uuid.UUID(organization_id),
        )
    return [
        {
            "document_id": str(r["document_id"]),
            "organization_id": str(r["organization_id"]),
            "file_name": r["file_name"],
            "content_type": r["content_type"],
            "size_bytes": int(r["size_bytes"]),
            "status": r["status"] or "Ready",
            "chunk_count": r["chunk_count"],
            "created_at": r["created_at"].isoformat(),
            "updated_at": r["updated_at"].isoformat(),
        }
        for r in rows
    ]


async def delete_file(document_id: str, organization_id: str | None = None) -> bool:
    _guard_local()
    doc_uuid = uuid.UUID(document_id)
    async with (await pool()).acquire() as conn, conn.transaction():
        await _ensure_schema(conn)
        if organization_id:
            owner = await conn.fetchval(
                f"SELECT organization_id FROM {config.DOCUMENTS_TABLE} WHERE id = $1",
                doc_uuid,
            )
            if owner is not None and owner != uuid.UUID(organization_id):
                raise OrganizationMismatchError("document_id belongs to a different organization_id.")

        res_files = await conn.execute(
            f"DELETE FROM {config.LOCAL_FILES_TABLE} WHERE document_id = $1", doc_uuid
        )
        res_chunks = await conn.execute(
            f"DELETE FROM {config.CHUNKS_TABLE} WHERE document_id = $1", doc_uuid
        )
        res_docs = await conn.execute(
            f"DELETE FROM {config.DOCUMENTS_TABLE} WHERE id = $1", doc_uuid
        )
    return any(r != "DELETE 0" for r in (res_files, res_chunks, res_docs))
