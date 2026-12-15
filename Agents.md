# Agents.md

Guide for AI coding agents and contributors working in this repository (**Cortex AI Infra**).

## 1. Service Responsibility & Boundaries

This repository is the Python AI/RAG service for Cortex. It works alongside an external **.NET backend** and a **frontend** (both in separate repositories):

- **Owned by the .NET backend:** users, organizations, auth, uploading files to S3, creating/updating rows in `public.documents` (`Pending` → `Processing` → `Ready` / `Failed`), enqueuing `document.ingest` jobs onto SQS, and consuming `cortex-ingestion-results`.
- **Owned by this service:**
  1. Consuming `document.ingest` jobs from SQS (`Sqs__JobsQueueUrl`).
  2. Downloading files from S3 (`S3__BucketName`) and extracting text (`.pdf`, `.docx`, `.txt`, `.md`).
  3. Chunking, embedding with Voyage AI (`voyage-4`), and writing rows into `public.document_chunks` on the shared Render PostgreSQL database.
  4. Publishing lifecycle events (`ingestion.started`, `ingestion.succeeded`, `ingestion.failed`) to SQS (`Sqs__ResultsQueueUrl`).
  5. Serving organization-scoped hybrid RAG answers via `POST /policy/stream` (SSE) using Groq.

**Never** modify backend-owned tables (`public.documents`, `public.organizations`, `public.users`, etc.) or run schema migrations on `public.document_chunks` — EF Core migrations in the .NET backend own the schema.

## 2. Layering Rules

Keep dependencies strictly directional:

```
routers/   (HTTP only)       ──► schemas/   (Pydantic validation)
                             ──► services/  (business logic, raises ServiceError)
workers/   (SQS background)  ──► services/
                             ──► repositories/queues.py
services/  (no HTTP, no SQL) ──► repositories/ (Postgres & S3 I/O only)
                             ──► core/         (config, clients, aws, errors, logs)
repositories/ (no rules)     ──► core/
```

- **Routers (`app/routers/`)**: Parse HTTP requests, call a service, return responses. Never write SQL or call AWS/LLM clients directly.
- **Services (`app/services/`)**: Contain all domain logic. Raise `ServiceError(status, message)` (defined in `app/core/errors.py`), never `HTTPException`.
- **Repositories (`app/repositories/`)**: Storage and external queue/object I/O only (`database.py`, `chunks.py`, `files.py`, `queues.py`). No business rules.
- **Core (`app/core/`)**: Shared singletons and configuration (`config.py`, `clients.py`, `aws.py`, `errors.py`, `logs.py`).

## 3. Critical Invariants

1. **Tenant isolation (`organization_id`):** Every read of `public.document_chunks` (`dense_search`, `sparse_search`, `list_documents`, `first_chunks`) MUST filter by `organization_id`. When writing chunks, `chunks.replace_document()` locks the parent `public.documents` row (`FOR SHARE`) and derives `organization_id` from the database row rather than trusting the message payload alone.
2. **Idempotent ingestion:** SQS delivers at-least-once. `chunks.replace_document()` deletes prior chunks for `document_id` and inserts new ones in a single transaction.
3. **Delete SQS job only after reporting:** In `app/workers/ingestion.py`, never call `delete_message` before `_report(...)` succeeds for the terminal state (`ingestion.succeeded` or `ingestion.failed`).
4. **No code in RAG answers:** `app/services/retrieval/code_filter.py` strips code lines from retrieved chunks before passing them to the LLM or returning them in the `sources` SSE event. Do not mutate stored chunks.
5. **Embedding dimension consistency:** All vectors in `public.document_chunks.embedding` must share the same `EMBED_DIM` (currently `512` in `.env`). Changing `EMBED_DIM` requires re-indexing existing documents.
6. **Secrets & environment:** `app/core/config.py` reads process environment variables only (it does not load `.env`). Never log `PG_DSN`, API keys, or AWS secret keys. Never commit `.env`.
7. **Match response language to query language:** Always respond in the same language as the user's latest query (if the query is in English, respond in English; if in Chinese, respond in Chinese; if in Thai, respond in Thai; if in Burmese/Myanmar, respond in Burmese; and likewise for any other language), regardless of the language of the retrieved documents or earlier conversation turns, unless the user explicitly asks for another language.

## 4. SQS Contract

### Consumed (`Sqs__JobsQueueUrl`)
```json
{
  "type": "document.ingest",
  "version": 1,
  "documentId": "<uuid>",
  "organizationId": "<uuid>",
  "bucket": "cortex-documents-dev-4112004",
  "key": "orgs/<orgId>/documents/<docId>.pdf",
  "contentType": "application/pdf",
  "sizeBytes": 85963,
  "fileName": "policy.pdf",
  "queuedAt": "2026-12-05T13:33:23Z"
}
```

### Published (`Sqs__ResultsQueueUrl`)
Three lifecycle event types (`Processing`, `Ready`, `Failed`):
- `ingestion.started` (`chunkCount: null`, `error: null`)
- `ingestion.succeeded` (`chunkCount: <int>`, `error: null`)
- `ingestion.failed` (`chunkCount: null`, `error: "<reason>"`)

```json
{
  "type": "ingestion.succeeded",
  "version": 1,
  "documentId": "<uuid>",
  "organizationId": "<uuid>",
  "chunkCount": 4,
  "error": null,
  "occurredAt": "2026-12-06T16:04:01.123456+00:00"
}
```

## 5. Local Development & Safe Testing

- **Run API + worker locally:**
  ```bash
  uvicorn app.main:app --reload --port 8000 --env-file .env
  ```
- **Run via Docker:**
  ```bash
  docker compose up --build
  ```
- **Run API without consuming live SQS jobs (safe for local HTTP tests):**
  ```bash
  INGESTION_WORKER=off uvicorn app.main:app --reload --port 8000 --env-file .env
  ```
- **Bootstrap/verify SQS queues (idempotent):**
  ```bash
  python -m app.repositories.queues
  ```
- **Testing rules for agents:**
  - Never delete messages from live SQS queues during testing; if peeking, use `VisibilityTimeout=0` and never call `delete_message`.
  - Never leave test rows in Render Postgres; wrap any live DB verification in a transaction and `rollback()`.
  - Run `python -m compileall -q app` after edits to catch syntax errors.
