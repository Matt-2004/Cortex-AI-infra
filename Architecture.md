# Architecture.md

System and code architecture for **Cortex AI Infra** — the document ingestion worker and organization-scoped hybrid RAG API.

## 1. System Context

```mermaid
flowchart LR
    FE["Frontend (Next.js)"] -->|Upload / List / Chat| BE[".NET Backend (Render)"]
    BE -->|PutObject| S3["AWS S3\n(cortex-documents-dev-*)"]
    BE -->|SendMessage\ndocument.ingest| SQSJ["AWS SQS Jobs\n(cortex-ingestion-jobs)"]
    SQSR["AWS SQS Results\n(cortex-ingestion-results)"] -->|Consume status updates| BE
    BE -->|Owns public.documents| PG[("Render PostgreSQL 18\n+ pgvector")]

    SQSJ -->|Long poll| AI["Cortex AI Infra\n(FastAPI + SQS Worker)"]
    AI -->|GetObject| S3
    AI -->|Embed chunks & queries| VOY["Voyage AI\n(voyage-4)"]
    AI -->|Write / Hybrid Search\npublic.document_chunks| PG
    AI -->|SendMessage\ningestion.started / succeeded / failed| SQSR
    AI -->|Stream completions| GROQ["Groq API\n(gpt-oss-20b)"]
    FE -.->|POST /policy/stream SSE| AI
```

## 2. Ingestion Pipeline (SQS + S3 → Postgres)

```mermaid
sequenceDiagram
    participant QJ as SQS Jobs Queue
    participant W as workers/ingestion.py
    participant QR as SQS Results Queue
    participant S3 as AWS S3
    participant V as Voyage AI
    participant DB as Render Postgres

    QJ->>W: receive_message (VisibilityTimeout=120s, renewed every 60s)
    W->>W: jobs.parse(body)
    W->>QR: send_message (type: "ingestion.started")
    W->>S3: get_object(bucket, key) (<= 20 MB)
    W->>W: load_file (.pdf / .docx / .txt / .md) + RecursiveCharacterTextSplitter
    W->>V: aget_text_embedding_batch(chunks)
    W->>DB: BEGIN -> SELECT organization_id FROM documents FOR SHARE
    W->>DB: DELETE old chunks -> COPY new rows into document_chunks -> COMMIT
    W->>QR: send_message (type: "ingestion.succeeded", chunkCount: N)
    W->>QJ: delete_message(ReceiptHandle)
```

### Error Handling & Retries
- **Visibility heartbeat:** While a job runs, `_keep_invisible()` extends the message visibility timeout every `WORKER_VISIBILITY_SECONDS / 2` seconds so large files are not redelivered mid-processing.
- **Permanent failures** (`BadJob`, `404` missing file/document, `413` >20 MB, `415` unsupported file type, `422` unreadable or empty text): publish `ingestion.failed` immediately and delete the job.
- **Transient failures** (`503` Voyage/Postgres outage, S3 network/throttling): do **not** publish `ingestion.failed`; set visibility backoff (`30s × attempt`, max 900s) and let SQS redeliver up to `WORKER_MAX_ATTEMPTS` (default `3`, below the queue's DLQ `maxReceiveCount` of `5`). On the final attempt, publish `ingestion.failed` and delete the job.
- **Queue bootstrap:** On startup, `app/repositories/queues.py` checks both configured queue URLs and creates any missing queue (along with its `-dlq` dead-letter queue and redrive policy) idempotently.

## 3. Retrieval & Streaming Answer Pipeline (`POST /policy/stream`)

```mermaid
flowchart TD
    REQ["POST /policy/stream\n{organizationId, question, top_k, history}"] --> OV["knowledge_base.overview(org_id)\nfirst chunk of up to 8 docs"]
    OV -->|Empty| EMPTY["SSE: sources [] -> EMPTY_KB_ANSWER -> done"]
    OV -->|Has docs| EMB["Voyage AI\naget_query_embedding(question)"]
    EMB --> SMALL{"is_about_assistant?\n(regex or cosine >= 0.60)"}
    SMALL -->|Yes| LLM
    SMALL -->|No| HYB["Parallel Hybrid Search\n(scoped by organization_id)"]
    HYB --> DENSE["Dense: pgvector cosine <=>\ntop 20"]
    HYB --> SPARSE["Sparse: Postgres to_tsvector / to_tsquery\ntop 20"]
    DENSE --> CF["code_filter.without_code()\nstrip code lines, drop <80 chars prose"]
    SPARSE --> CF
    CF --> GATE{"sparse empty AND\nbest_dense < MIN_DENSE_SCORE?"}
    GATE -->|Yes| NOHITS["hits = []"] --> LLM
    GATE -->|No| RRF["Reciprocal Rank Fusion\nΣ 1 / (60 + rank), top_k"] --> LLM
    LLM["Groq AsyncGroq stream=True\nsystem prompt + last 6 history turns + overview + hits"] --> SSE["SSE Stream:\nsources -> token... -> done"]
```

## 4. Shared Database Schema

Owned by the .NET backend's EF Core migrations on Render PostgreSQL (`pgvector` enabled):

- **`public.documents`** *(read-only from AI Infra)*
  - `id uuid PK`, `organization_id uuid`, `file_name`, `content_type`, `size_bytes`, `s3_key`, `status` (`Pending` | `Processing` | `Ready` | `Failed`), `chunk_count`, `error`, `queued_at`, `created_at`, `updated_at`.
- **`public.document_chunks`** *(written & queried by AI Infra)*
  - `id uuid PK`
  - `document_id uuid NOT NULL` (`FK → public.documents(id) ON DELETE CASCADE`)
  - `organization_id uuid NOT NULL` (`FK → public.organizations(id) ON DELETE CASCADE`, indexed)
  - `chunk_index int4 NOT NULL` (`UNIQUE (document_id, chunk_index)`)
  - `content text NOT NULL` (raw chunk prose; searched with Postgres `to_tsvector('english', content)`)
  - `embedding vector` (`EMBED_DIM` dimensions, cosine distance `<=>`)
  - `token_count int4` (estimated `(len(content) + 3) // 4`)
  - `metadata jsonb NOT NULL` (`file_name`, `file_type`, `title`, `page_number`, `s3_key`, `content_type`)
  - `created_at timestamptz NOT NULL DEFAULT now()`

## 5. Repository Structure

```
app/
  main.py                       FastAPI app, CORS, ServiceError handler, /health, worker lifespan
  core/
    config.py                   Environment-driven settings (CORTEX_AI_DATABASE_URL, S3__*, Sqs__*, models)
    clients.py                  AsyncGroq & VoyageEmbedding singletons
    aws.py                      Cached boto3 S3 and SQS clients (standard retries)
    errors.py                   ServiceError(status, message)
    logs.py                     "cortex" logger
  repositories/
    database.py                 asyncpg pool with pgvector codec & idle connection lifetime
    chunks.py                   Transactional COPY replace_document, org-scoped dense/sparse SQL
    files.py                    S3 object download with 20 MB limit
    queues.py                   Idempotent SQS queue + DLQ bootstrap
  services/
    documents/
      ingestion.py              PDF (pymupdf), DOCX (python-docx), TXT/MD -> chunk -> embed -> store
      jobs.py                   SQS job parser -> S3 download -> ingestion.ingest
      knowledge_base.py         Org-scoped list, delete, overview
    retrieval/
      query.py                  Multilingual small-talk / "about assistant" classifier
      search.py                 Parallel dense + sparse + RRF + relevance gate
      code_filter.py            Strips code lines from retrieved chunks
    chat/
      answer.py                 SSE streaming orchestrator
      prompts.py                Multilingual system prompt & empty-KB response
  routers/
    chat.py                     POST /policy/stream
    documents.py                GET /documents, POST/DELETE /documents/{document_id}
  schemas/
    chat.py                     PolicyQuestion (accepts organizationId or organization_id), ChatTurn
  workers/
    ingestion.py                Async SQS consumer pool + 3-state result publisher
```

## 6. Deployment Modes

- **Single container (default, `INGESTION_WORKER=auto`):** `app/main.py` runs the FastAPI HTTP server and spawns `WORKER_CONCURRENCY` (default `2`) async SQS consumer tasks inside its lifespan. Used by `Dockerfile` and `docker-compose.yaml`.
- **Split API + worker (for independent scaling):** Run the API with `INGESTION_WORKER=off` and run one or more worker replicas via `python -m app.workers.ingestion`.
