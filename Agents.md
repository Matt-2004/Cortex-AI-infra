# Agents.md

Guide for AI coding agents and contributors working in this repository (**Cortex AI Infra**).

## 1. Service Responsibility & Boundaries

This repository is the unified Python AI/RAG service for Cortex (deployed on AWS EC2 via AWS ECR). It works alongside an external **.NET backend** and a **frontend** (both in separate repositories):

- **Owned by the .NET backend:** users, organizations, auth, uploading files to S3, creating/updating rows in `public.documents` (`Pending` → `Processing` → `Ready` / `Failed`), EF Core migrations on `public.*`, enqueuing `document.ingest` jobs onto SQS, and consuming `cortex-ingestion-results`.
- **Owned by this service:**
  1. Consuming `document.ingest` jobs from SQS (`Sqs__JobsQueueUrl`), downloading `.pdf`/`.docx`/`.txt`/`.md` from S3 (`S3__BucketName`), chunking & embedding with Voyage AI (`voyage-4`, 512-dim), writing rows into `public.document_chunks`, and publishing lifecycle events (`ingestion.started`, `ingestion.succeeded`, `ingestion.failed`) to SQS (`Sqs__ResultsQueueUrl`).
  2. Serving organization-scoped & website-scoped hybrid Policy RAG via `POST /policy/stream`, `POST /api/v1/ai/process`, and `POST /api/v1/ai/process/stream` (SSE) using Groq.
  3. Multilingual 5-stage Intent Classification (`POST /api/v1/intent/classify`, `intent_classification/`) using local TensorFlow Keras + Voyage AI semantic scorer + Groq LLM fallback.
  4. Universal Website Ingestion (`POST /api/v1/websites/ingest`, `website_ingestion/` + `web_crawl/`): SSRF-protected hybrid crawling → multi-label page classification → dual indexing into AI-owned PostgreSQL tables (`rec_entities`, `ing_websites`, `ing_jobs`, `ing_pages`, `ing_documents`, `ing_document_chunks`).
  5. Multi-domain Recommendation retrieval (`POST /api/v1/recommendations/*`, `web_crawl/recommendation/`) and unified intent routing (`POST /api/v1/ai/process`, `POST /api/v1/ai/process/stream`).

**Never** modify backend-owned tables (`public.documents`, `public.organizations`, `public.users`, etc.) or run schema migrations on `public.document_chunks` — EF Core migrations in the .NET backend own `public.*`. AI-owned migrations (`AUTO_CREATE_AI_TABLES=true`) may only create `rec_*` and `ing_*` tables via `IF NOT EXISTS`.

## 2. Layering Rules & Repo Separation

Keep dependencies strictly directional:

```text
routers/   (HTTP only)       ──► schemas/   (Pydantic validation)
                             ──► services/  (business logic, raises ServiceError)
workers/   (SQS background)  ──► services/
                             ──► repositories/queues.py
services/  (no HTTP, no SQL) ──► repositories/ (Postgres, S3, SQS I/O only)
                             ──► intent_classification/ · web_crawl/ · website_ingestion/
                             ──► infrastructure/cache/ · core/
repositories/ (no rules)     ──► core/
```

- **Routers (`app/routers/`)**: Parse HTTP requests, call a service, return responses. Never write SQL or call AWS/LLM clients directly.
- **Services (`app/services/`)**: Contain all domain logic. Raise `ServiceError(status, message)` (defined in `app/core/errors.py`), never `HTTPException`.
- **Repositories (`app/repositories/`)**: Storage and external queue/object I/O only (`database.py`, `chunks.py`, `files.py`, `queues.py`, `cache.py`). No business rules.
- **Core (`app/core/`)**: Shared singletons and configuration (`config.py`, `clients.py`, `aws.py`, `errors.py`, `logs.py`, `rate_limit.py`).
- **Keep runtime and test/research code separated:**
  - Runtime packages: `app/`, `intent_classification/`, `web_crawl/`, `website_ingestion/`, `infrastructure/`, `Intent_classifier/` (model artifacts only).
  - Non-runtime: `tests/` (all unit, integration, and fixture files), `evaluation/` (AI evaluation framework & datasets, excluded from production Docker image), `benchmarks/`, `notebooks/`, `diagrams/`. Never place tests, evaluation code, notebooks, or scratch outputs inside runtime packages, and never install `requirements-eval.txt` into the production `Dockerfile`.

## 3. Critical Invariants

1. **Tenant isolation (`organization_id` / `tenant_id` / `website_id`):**
   - Every read of `public.document_chunks` (`dense_search`, `sparse_search`, `list_documents`, `first_chunks`) MUST filter by `organization_id`. When writing chunks, `chunks.replace_document()` locks the parent `public.documents` row (`FOR SHARE`) and derives `organization_id` from the database row rather than trusting the message payload alone.
   - Every read/write of `rec_entities` and `ing_*` MUST filter by `website_id` and/or `tenant_id`.
2. **Idempotent ingestion:** SQS delivers at-least-once. `chunks.replace_document()` deletes prior chunks for `document_id` and inserts new ones in a single transaction. Website refreshes skip unchanged pages via `content_hash` and never delete existing records on transient `5xx` crawl failures.
3. **Delete SQS job only after reporting:** In `app/workers/ingestion.py`, never call `delete_message` before `_report(...)` succeeds for the terminal state (`ingestion.succeeded` or `ingestion.failed`).
4. **No code in RAG answers & block out-of-domain code requests:**
   - `app/services/retrieval/code_filter.py` strips code lines from retrieved chunks before passing them to the LLM or returning them in `sources`. Do not mutate stored chunks.
   - `intent_classification/rules.py` rejects code-generation/out-of-domain prompts as `clarification_needed` without blocking legitimate business queries (e.g. `"best Python course online"`, `"promo codes"`).
5. **Embedding dimension & driver safety:**
   - All vectors in `public.document_chunks`, `rec_entities`, and `ing_document_chunks` MUST share `EMBED_DIM` (`512` with Voyage AI `voyage-4`). Changing `EMBED_DIM` requires re-indexing.
   - **Never reintroduce `psycopg` / `libpq`** alongside `tensorflow-cpu` on Linux `x86_64` — `libpq`'s OpenSSL conflicts with TensorFlow's BoringSSL and causes `free(): invalid pointer` (`SIGABRT`). Use the pure-Python `pg8000` connection pool in `web_crawl/recommendation/storage/pg_driver.py` (for sync AI tables) and `asyncpg` (for `public.document_chunks`).
6. **Never leak internal query vectors:** `IntentService.classify(..., return_query_vector=True)` passes the Voyage `voyage-4` query vector internally to downstream Recommendation / Policy RAG to avoid duplicate Voyage calls; `AIService` MUST pop `_query_vector` and `_query_vector_model` before returning HTTP JSON or writing cache entries.
7. **SSRF & untrusted web content:** Every crawled URL and redirect MUST pass `web_crawl/url_validator.py` (HTTP/HTTPS only, DNS check, block localhost/private/metadata IPs). Never auto-crawl websites on ordinary chat messages. Treat crawled text as untrusted data (`<UNTRUSTED_ENTITY_DATA>` / `<UNTRUSTED_POLICY_EXCERPTS>`).
8. **No fake pipelines or irrelevant recommendations:** Keep `agentic` explicitly returning `status: "not_implemented"` until built. Never silently relax strict hard filters, and keep the Recommendation relevance cutoff (`REC_MIN_DENSE_SCORE = 0.45` with stop-word-filtered BM25) so unrelated queries return empty rather than random items.
9. **Secrets & environment:** `app/core/config.py` reads process environment variables only (`Host` / `PG_DSN` / `DATABASE_URL`). Never log DSNs, API keys, or AWS secrets. Never commit `.env`.
10. **Match response language to query language:** Always respond in the same language as the user's latest query (English, Thai, Chinese, Burmese, etc.) across Policy RAG, intent clarification, and non-English recommendation explanations, unless the user explicitly asks for another language.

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

## 5. Deployment, Running & Safe Testing

- **Run API + SQS worker:**
  ```bash
  uvicorn app.main:app --host 0.0.0.0 --port 8000 --env-file .env
  ```
- **Run API without consuming live SQS jobs (safe for HTTP testing):**
  ```bash
  INGESTION_WORKER=off uvicorn app.main:app --reload --port 8000 --env-file .env
  ```
- **Run via Docker:**
  ```bash
  docker compose up --build
  ```
- **CI/CD (`.github/workflows/deploy-ec2.yml`):** ECR repository has **immutable image tags** — always push auto-incremented `ec2-v<N>-amd64` tags (never `:latest`).
- **Bootstrap/verify SQS queues (idempotent):**
  ```bash
  python -m app.repositories.queues
  ```
- **Testing & verification rules for agents:**
  - Never delete messages from live SQS queues during testing; if peeking, use `VisibilityTimeout=0` and never call `delete_message`.
  - Never leave test rows in Render Postgres; wrap any live DB verification in a transaction and `rollback()`.
  - After edits, always run:
    ```bash
    python -m compileall -q app intent_classification web_crawl website_ingestion infrastructure evaluation
    python -m evaluation.cli validate-datasets
    pytest -q
    ```
