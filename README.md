# Cortex policy assistant

AI infrastructure for answering questions from an organization's knowledge base of documents
(store policies, course guidelines, …), with answers streamed with numbered sources. The backend
owns uploads, organizations, and the `public.documents` table; this service consumes ingestion jobs
over SQS, fetches files from S3, writes chunks into `public.document_chunks` on the shared Render
Postgres database, and serves organization-scoped retrieval over HTTP.

```
INGESTION   Backend uploads file to S3 -> SQS jobs queue (document.ingest)
   app/workers/ingestion.py + app/services/documents/jobs.py:
                  S3 download -> PDF / DOCX / TXT / MD -> recursive chunks -> Voyage AI voyage-4
                  -> Render Postgres public.document_chunks (scoped by organization_id)
                  -> SQS results queue (ingestion.started / ingestion.succeeded / ingestion.failed)

RETRIEVAL   POST /policy/stream {"organizationId", "question", "history"}
   app/services/chat/answer.py: "who are you?" / "what can I ask?" -> answered from the org's documents
                  otherwise: question -> Voyage AI voyage-4
                  -> Postgres public.document_chunks (WHERE organization_id = $1):
                     vector search + full-text search -> RRF
                  -> Groq chat model (stream=True)
                  -> SSE events: sources -> token… → done
```

## Files

```
app/                        the API + SQS worker (each file's header says what it receives/returns)
  main.py                   FastAPI app: CORS, routers, /health, ServiceError -> JSON, worker lifespan
  routers/                  HTTP only: parse request -> call a service -> response
    chat.py                 POST /policy/stream
    documents.py            GET /documents, POST /documents/{document_id}, DELETE /documents/{document_id}
  schemas/                  request bodies
    chat.py                 PolicyQuestion, ChatTurn
  services/                 the logic (no HTTP, no SQL)
    documents/              ingest, list and delete document chunks
      ingestion.py          loaders (PDF/DOCX/TXT/MD) -> recursive chunks -> embed -> store
      jobs.py               parses SQS job -> S3 download -> ingestion.ingest
      knowledge_base.py     list / delete document chunks, org document overview (code removed)
    retrieval/              find the passages that match a question
      query.py              "about the assistant?" detection
      search.py             hybrid search (org-scoped): RRF fusion + relevance gate
      code_filter.py        cuts code out of retrieved chunks
    chat/                   write the answer
      answer.py             the answer pipeline, streamed as SSE
      prompts.py            every model instruction and fixed answer
  repositories/             storage only: Postgres and S3, no business rules
    database.py             asyncpg pool (Render Postgres + pgvector codec)
    chunks.py               replace_document, dense/sparse search, list/delete, first chunks
    files.py                S3 object download with size guard
    queues.py               ensures the SQS jobs/results queues (and DLQs) exist
  workers/                  background loops
    ingestion.py            SQS jobs consumer -> jobs.run -> SQS results publisher
  core/                     shared by every layer
    config.py               every setting, from environment variables
    clients.py              Groq chat client, Voyage embeddings
    aws.py                  boto3 S3 and SQS clients
    errors.py               ServiceError(status, message), raised by services
    logs.py                 "cortex" logger
RAG.ipynb                   local notebook experiments
ecommerce_policies.pdf      sample policy document
docker-compose.yaml         runs rag-service with .env (no local Postgres container)
Dockerfile
requirements.txt
```

## Run

```bash
# 1. Configure .env:
#    CORTEX_AI_DATABASE_URL (Render Postgres), GROQ_API_KEY, VOYAGE_API_KEY, EMBED_DIM,
#    S3__BucketName / S3__Region / S3__AccessKeyId / S3__SecretAccessKey,
#    Sqs__JobsQueueUrl / Sqs__ResultsQueueUrl / Sqs__Region / Sqs__AccessKeyId / Sqs__SecretAccessKey

# 2. Python packages
pip install -r requirements.txt

# 3. API + embedded SQS ingestion worker (worker starts automatically when Sqs__JobsQueueUrl is set)
uvicorn app.main:app --reload --port 8000 --env-file .env
```

Or with Docker:

```bash
docker compose up --build
```

To run the SQS ingestion worker as its own process instead of inside the API, set
`INGESTION_WORKER=off` on the API and run:

```bash
python -m app.workers.ingestion
```

To verify or bootstrap the SQS queues (and their DLQs) ahead of time:

```bash
python -m app.repositories.queues
```

Example requests:

```bash
curl localhost:8000/health
curl "localhost:8000/documents?organizationId=<org-uuid>"
curl -N -X POST localhost:8000/policy/stream -H 'Content-Type: application/json' \
     -d '{"organizationId": "<org-uuid>", "question": "How many days do I have to return an item?"}'
```

## SQS ingestion contract

The worker consumes from `Sqs__JobsQueueUrl` and publishes outcomes to `Sqs__ResultsQueueUrl`.

**Job message (consumed):**

```json
{
  "type": "document.ingest",
  "version": 1,
  "documentId": "23a841fa-069d-4b23-a1b2-842a6ee15c37",
  "organizationId": "2833402c-11c9-4309-a82a-7a552c5221f7",
  "bucket": "cortex-documents-dev-4112004",
  "key": "orgs/2833402c-11c9-4309-a82a-7a552c5221f7/documents/23a841fa-069d-4b23-a1b2-842a6ee15c37.docx",
  "contentType": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  "sizeBytes": 85963,
  "fileName": "CSX3006_worksheet4.docx",
  "queuedAt": "2026-12-05T13:33:23.5395027Z"
}
```

- `documentId` and `key` are required; `bucket` defaults to `S3__BucketName`.
- Re-processing the same `documentId` replaces its rows in `public.document_chunks` inside one
  transaction (idempotent on SQS redelivery).
- Transient errors (`5xx`, S3/DB/Voyage outages) retry up to `WORKER_MAX_ATTEMPTS` (default `3`,
  with `30s × attempt` visibility backoff) before publishing a `Failed` result. Permanent errors
  (bad JSON, missing document/object, unsupported file type, >50 MB, no text) publish `Failed`
  immediately and delete the job.
- The job message is deleted only after the result message is sent.

**Result messages (published to `Sqs__ResultsQueueUrl`):**

Three lifecycle events map to the backend's `Processing`, `Ready`, and `Failed` document statuses:
`ingestion.started` (sent when the worker picks up the job), `ingestion.succeeded` (with
`chunkCount`), and `ingestion.failed` (with `error`):

```json
{
  "type": "ingestion.succeeded",
  "version": 1,
  "documentId": "23a841fa-069d-4b23-a1b2-842a6ee15c37",
  "organizationId": "2833402c-11c9-4309-a82a-7a552c5221f7",
  "chunkCount": 4,
  "error": null,
  "occurredAt": "2026-12-06T16:04:01.123456+00:00"
}
```

## How an answer is made

1. **Ingestion**: pymupdf reads a PDF page by page (`page_number` metadata); python-docx reads
   Word `.docx` paragraphs and tables in document order; `.txt` and `.md` become one document each.
   Recursive chunking (`RecursiveCharacterTextSplitter` via LlamaIndex `LangchainNodeParser`, 400
   characters, 50 overlap) splits on paragraphs, lines, sentences, and words. Chunks are embedded
   with Voyage AI (`voyage-4`) and stored in `public.document_chunks` with their `document_id` and
   `organization_id`.
2. **Small talk**: greetings and questions like "who are you?" or "what can I ask?" (matched by
   wording, or by embedding similarity ≥ `ABOUT_SIMILARITY` to example phrasings) skip search;
   `sources` is `[]`.
3. **Search**: within the requested `organizationId`, the question is searched dense (pgvector
   cosine `<=>`) and sparse (Postgres `to_tsvector`/`to_tsquery` full-text), 20 candidates each.
   The two lists are fused with Reciprocal Rank Fusion (`Σ 1 / (60 + rank)`) and the top `top_k`
   are kept.
4. **No code**: code lines are cut out of every retrieved chunk, and chunks that are almost all
   code are dropped, so code never reaches the model or the `sources` event.
5. **Answer**: the Groq model (`GROQ_LLM_MODEL`, default `openai/gpt-oss-20b`) answers from the
   organization's document overview, retrieved passages, and last 6 `history` turns.

## API

### Knowledge base (`/documents`)

| Route | Body / Query | Returns |
|---|---|---|
| `GET /health` | | `{"status": "ok"}` |
| `GET /documents` | `?organization_id=<uuid>` (or `organizationId`) | `{"sources": [{"document_id", "title", "file_name", "content_type", "status", "chunks", "ingested_at"}]}` |
| `POST /documents/{document_id}` | multipart `file`: `.pdf`, `.docx`, `.txt`, `.md`, max 50 MB | `{"document_id", "organization_id", "title", "chunks"}` |
| `DELETE /documents/{document_id}` | | `204`, or `404` if no chunks exist for that document |

### Retrieval (`POST /policy/stream`)

Request: `{"organizationId": uuid (or "organization_id"), "question": string (1–1000 chars), "top_k": int (1–10, default 6), "history": [{"role": "user" | "assistant", "content": string}, …]}`.

Response: `text/event-stream`, events in this order:

| Event | Data |
|---|---|
| `sources` | `[{"n", "node_id", "document_id", "page", "title", "rrf", "dense", "sparse", "text"}, …]`, always first, may be `[]` |
| `token` | `{"text": "…"}`, repeated |
| `done` | `{}` |
| `error` | `{"message": "…"}`, sent instead of the rest if something fails |

## Settings

`app/core/config.py` reads environment variables only (it does not load `.env`):

| Variable | Default |
|---|---|
| `CORTEX_AI_DATABASE_URL` | Render Postgres URL (`postgresql://user:password@host:5432/database?sslmode=require`); `DATABASE_URL` is accepted as fallback |
| `PG_SSLMODE` | `require` (or `sslmode` from `CORTEX_AI_DATABASE_URL`) |
| `GROQ_API_KEY` | required |
| `GROQ_LLM_MODEL` | `openai/gpt-oss-20b` |
| `VOYAGE_API_KEY` | required |
| `VOYAGE_MODEL` | `voyage-4` |
| `EMBED_DIM` | `1024` (or `256`, `512`, `2048`; all stored chunks must use the same dimension) |
| `S3__BucketName` (`S3_BUCKET`) | default S3 bucket when a job omits `bucket` |
| `S3__Region` (`AWS_REGION`) | `ap-southeast-1` |
| `S3__AccessKeyId`, `S3__SecretAccessKey` | optional (falls back to boto3's standard credential chain) |
| `Sqs__JobsQueueUrl` (`SQS_JOBS_QUEUE_URL`) | SQS queue URL for incoming ingestion jobs |
| `Sqs__ResultsQueueUrl` (`SQS_RESULTS_QUEUE_URL`) | SQS queue URL for ingestion results |
| `Sqs__Region` | defaults to `S3__Region` |
| `Sqs__AccessKeyId`, `Sqs__SecretAccessKey` | optional (falls back to boto3's standard credential chain) |
| `INGESTION_WORKER` | `auto` (`on`/`off`; `auto` starts the worker inside FastAPI when `Sqs__JobsQueueUrl` is set) |
| `WORKER_CONCURRENCY` | `2` |
| `WORKER_MAX_ATTEMPTS` | `3` |
| `WORKER_VISIBILITY_SECONDS` | `120` (renewed while processing) |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `400`, `50` (characters) |
| `MIN_DENSE_SCORE` | `0.35` |
| `ASSISTANT_NAME` | `the Cortex assistant` |
| `ABOUT_SIMILARITY` | `0.60` |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` |
