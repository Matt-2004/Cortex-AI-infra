# Architecture.md

System and code architecture for **Cortex AI Infra** — the unified FastAPI AI service for Intent Classification, Universal Website Ingestion, Multi-Domain Recommendation, and Organization/Website Policy RAG.

*(Editable Excalidraw versions of these diagrams live in [diagrams/](file:///Users/gg/Desktop/RAG/diagrams).)*

---

## 1. Full System Context

```mermaid
flowchart LR
    FE["Frontend Web App"] -->|Chat & Website URLs| EDGE["Cloudflare Tunnel / HTTPS"]
    FE -->|Auth & File Uploads| BE[".NET Backend API"]
    EDGE --> AI["EC2 (Linux x86_64)\nCortex FastAPI AI Service\n+ Rate Limiter + SQS Worker"]

    BE -->|PutObject| S3["AWS S3\n(Uploaded Files)"]
    BE -->|document.ingest| SQSJ["AWS SQS Jobs Queue"]
    SQSR["AWS SQS Results Queue"] -->|started / succeeded / failed| BE
    BE -->|Owns public.* schema| PG[("Render PostgreSQL\n+ pgvector (Host DB)")]

    SQSJ -->|Long poll| AI
    S3 -->|GetObject| AI
    AI -->|Publish status| SQSR

    AI -->|Shared 512-d Embeddings\nvoyage-4| VOY["Voyage AI API"]
    AI -->|Intent Fallback & Policy Answers\ngpt-oss-20b| GROQ["Groq LLM API"]
    AI -->|asyncpg + pg8000 Pool| PG
    AI -.->|Optional, disabled in prod| REDIS[("Redis Cache")]
```

### Service Boundaries
- **Owned by .NET Backend:** users, organizations, authentication, S3 file uploads, EF Core migrations on `public.documents` and `public.document_chunks`, enqueuing `document.ingest` on SQS, and consuming `cortex-ingestion-results`.
- **Owned by Cortex AI Infra:**
  1. Consuming SQS `document.ingest` jobs and indexing uploaded file chunks into `public.document_chunks`.
  2. Universal website crawling, entity/policy indexing into AI-owned `rec_*` and `ing_*` tables.
  3. 5-stage multilingual intent classification and unified routing (`/api/v1/ai/process` & `/api/v1/ai/process/stream`).
  4. Policy RAG (`/policy/stream` and website-scoped RAG) and Recommendation retrieval.

---

## 2. User Chat & Intent Routing Flow (`POST /api/v1/ai/process` & `/process/stream`)

```mermaid
flowchart TD
    REQ["POST /api/v1/ai/process\nor /api/v1/ai/process/stream"] --> RL["Sliding-Window Rate Limiter\n(per X-Tenant-Id or IP)"]
    RL --> S12["Stage 1 & 2: Context, Language & Rules\n(EN / TH / ZH / MY + OOD Code Guard)"]
    S12 -->|Out-of-domain / Gibberish| CLAR["clarification_needed\n(0 API calls, < 1ms)"]
    S12 -->|High-precision rule > 0.80| ROUTE["Intent Router"]
    S12 -->|No rule hit| S3["Stage 3: Prediction Fusion\nLocal Keras CPU (0.45) + Voyage-4 Semantic (0.55)\nsemantic_relevance_floor = 0.40\n(Captures 512-d query vector for reuse)"]
    S3 --> S4{"Stage 4:\nConfidence >= 0.80?"}
    S4 -->|Yes| ROUTE
    S4 -->|No| S5["Stage 5: Groq LLM Fallback\n(gpt-oss-20b, no thinking)"]
    S5 -->|Solved| ROUTE
    S5 -->|Unclear / OOD| CLAR

    ROUTE -->|policy + reused query vector| POL["Policy RAG Pipeline\nHybrid Dense + Sparse on\ning_document_chunks or public.document_chunks\n-> Code Filter -> Groq Grounded Answer (SSE)"]
    ROUTE -->|recommendation + reused query vector| REC["Recommendation Pipeline\nQuery Parser -> 1 Pooled pg8000 Query (rec_entities)\n-> Strict Hard Filters -> In-Memory Cosine + Stop-Word BM25\n-> Relevance Gate (>= 0.45) -> Final Ranker\n-> Groq Explanation Localization (non-EN only)"]
    ROUTE -->|agentic| AG["Agentic Pipeline\nstatus: not_implemented"]
```

### Key Latency & Quality Design Choices
- **Single Voyage API call per request:** The 512-dim `voyage-4` query embedding computed in Intent Classification Stage 3 is forwarded internally to Recommendation retrieval and Policy RAG (and stripped before returning HTTP JSON or writing cache entries).
- **Single Postgres round-trip in Recommendation:** `PostgresRepository.list_entities_with_vectors()` fetches entities + `embedding::text` in 1 pooled `pg8000` `SELECT` (for catalogs `<= 2,000` items), scoring exact cosine similarity and stop-word-filtered BM25 in memory (`<1 ms`). Larger catalogs automatically fall back to pgvector HNSW `vector_search` + Postgres FTS.
- **Pure-Python `pg8000` Connection Pool:** `web_crawl/recommendation/storage/pg_driver.py` maintains a thread-safe bounded pool per DSN (closed cleanly on FastAPI shutdown), avoiding Linux `x86_64` TensorFlow BoringSSL vs `libpq` OpenSSL crashes while reusing TLS connections.
- **Irrelevance protection:** Out-of-domain code/trivia prompts are blocked before retrieval (`clarification_needed`), and Recommendation rejects unrelated queries when `sparse_hits == []` and `best_dense < REC_MIN_DENSE_SCORE` (`0.45`).

---

## 3. Universal Website Ingestion Flow (`POST /api/v1/websites/ingest`)

```mermaid
flowchart TD
    URL["POST /api/v1/websites/ingest\n{url} -> HTTP 202 (website_id, job_id)"] --> SSRF["URL Validation & SSRF Guard\n(HTTP/HTTPS only, DNS check, block private/metadata IPs)"]
    SSRF --> DISC["Website Discovery\nrobots.txt, Sitemaps, Nav/Footer, Prioritized Frontier"]
    DISC --> CRAWL["Hybrid Two-Tier Crawler\n1. Async httpx HTML\n2. Crawl4AI/Playwright (if INSTALL_BROWSER=true)\n   OR Public JSON API Probe (SPA fallback)"]
    CRAWL --> UIR["Preprocessor -> CrawlPageIR (UIR)\nClean text, Markdown, JSON-LD, Language, SHA-256 content_hash"]
    UIR --> CLS["Multi-Label Page Classifier\n(Mixed pages route to BOTH pipelines)"]

    CLS -->|entity_listing / entity_detail / pricing| ENT["Entity Pipeline\nDiscovery -> Schema Registry & Normalization -> Dedup"]
    CLS -->|policy / faq / general_information| DOC["Document Pipeline\nVerbatim Policy Extraction -> Heading-Aware Chunker (400/75 tok)"]

    ENT --> EMB["Shared Embedding Service\nVoyage AI voyage-4 (512-dim, incremental by content_hash)"]
    DOC --> EMB

    EMB --> RECDB[("Postgres: rec_entities\n(Recommendation Vector Index)")]
    EMB --> INGDB[("Postgres: ing_documents &\ning_document_chunks\n(Website Policy Vector Index)")]

    RECDB --> READY["Update ing_websites & ing_jobs -> READY\ncapabilities: recommendation=true, policy_question=true, agentic=false"]
    INGDB --> READY
```

---

## 4. Uploaded Document Ingestion Flow (AWS SQS + S3 → Postgres)

```mermaid
sequenceDiagram
    participant QJ as SQS Jobs Queue
    participant W as app/workers/ingestion.py
    participant QR as SQS Results Queue
    participant S3 as AWS S3
    participant V as Voyage AI
    participant DB as Render Postgres

    QJ->>W: receive_message (VisibilityTimeout=120s, heartbeat every 60s)
    W->>W: jobs.parse(body)
    W->>QR: send_message (ingestion.started)
    W->>S3: get_object(bucket, key) (<= 50 MB)
    W->>W: extract (.pdf / .docx / .txt / .md) + RecursiveCharacterTextSplitter
    W->>V: aget_text_embedding_batch(chunks)
    W->>DB: BEGIN -> SELECT organization_id FROM public.documents FOR SHARE
    W->>DB: DELETE prior chunks -> COPY new rows into public.document_chunks -> COMMIT
    W->>QR: send_message (ingestion.succeeded, chunkCount: N)
    W->>QJ: delete_message(ReceiptHandle)
```

- **Permanent failures** (`404`, `413`, `415`, `422`, bad payload): report `ingestion.failed` and delete SQS message.
- **Transient failures** (`503`, throttling, network): exponential visibility backoff (`30s × attempt`, max `900s`) up to `WORKER_MAX_ATTEMPTS` (default `3`); report `ingestion.failed` only after final attempt.

---

## 5. Database Schema Separation (Shared Render PostgreSQL + pgvector)

### Backend-Owned Tables (Never Migrated by AI Infra)
- **`public.documents`** *(read-only lock `FOR SHARE` during SQS ingestion)*
- **`public.document_chunks`** *(written by SQS worker, queried by org-scoped Policy RAG; always filtered by `organization_id`)*

### AI-Owned Tables (Auto-created via `IF NOT EXISTS` when `AUTO_CREATE_AI_TABLES=true`)
- **Recommendation Index** ([001_initial_recommendation_schema.sql](file:///Users/gg/Desktop/RAG/web_crawl/recommendation/storage/migrations/001_initial_recommendation_schema.sql)):
  - `rec_entities` (`id`, `website_id`, `entity_type`, `name`, `description`, `category`, `tags`, `attributes JSONB`, `semantic_text`, `content_hash`, `embedding vector(512)` HNSW, `fts_vector` GIN)
  - `rec_entity_schemas`, `rec_feedback_events`
- **Website Ingestion & Policy Index** ([002_universal_ingestion_schema.sql](file:///Users/gg/Desktop/RAG/website_ingestion/migrations/002_universal_ingestion_schema.sql)):
  - `ing_websites`, `ing_jobs`, `ing_pages` (ETag & `content_hash` incremental tracking)
  - `ing_documents`, `ing_document_chunks` (`embedding vector(512)` HNSW + FTS, scoped by `website_id` and `tenant_id`)

---

## 6. Layering & Dependency Rules

Dependencies are strictly directional:

```text
routers/   (HTTP only)       ──► schemas/   (Pydantic validation)
                             ──► services/  (business logic, raises ServiceError)
workers/   (SQS background)  ──► services/
                             ──► repositories/queues.py
services/  (no HTTP, no SQL) ──► repositories/ (Postgres, S3, SQS I/O)
                             ──► intent_classification/ · web_crawl/ · website_ingestion/
                             ──► infrastructure/cache/ · core/
repositories/ (no rules)     ──► core/
```

---

## 7. AI Evaluation Architecture (`evaluation/`)

The evaluation framework runs completely outside the production request lifecycle (excluded from the production Docker image via `.dockerignore`, with optional dependencies in `requirements-eval.txt`) and reuses Cortex's live pipelines directly:

```mermaid
flowchart TB
    CLI["CLI & CI Runner\npython -m evaluation.cli\n(.github/workflows/eval.yml)"] --> ORCH["EvaluationOrchestrator\n(CostTracker + Seed + Concurrency)"]
    DS["Versioned Datasets\nevaluation/datasets/*/v1.json\n(Schema & Leakage Validation)"] --> ORCH

    ORCH --> EV["Component & System Evaluators\nIntent · Crawl · Retrieval · RAG\nRecommendation · Agentic Sandbox\nEnd-to-End · Cache · Performance"]
    EV --> PROD["Reused Cortex Services\nintent_classification · website_ingestion\nweb_crawl/recommendation · AIService · CacheService"]
    EV --> MET["Deterministic Metrics\n(sklearn/fallback, IR, RAG, Constraints, Latency)"]
    EV -.-> JUDGE["Optional LLM-as-a-Judge\n(Untrusted-tag isolation, retries, human calibration)"]
    EV --> OBS["EvaluationObserver\n(PII-scrubbed traces, optional Langfuse)"]

    ORCH --> REG["Regression Engine\n(Baseline vs Candidate Diff + Gates)"]
    ORCH --> REP["Report Formatters\n(JSON · Markdown · HTML)"]
```

---

## 8. Deployment Architecture (EC2 + ECR + GitHub Actions)

- **Docker image (`Dockerfile`):** Slim Python 3.12 CPU image (`tensorflow-cpu`, pure-Python `pg8000`, `httpx` crawler). Excludes `evaluation/`, `tests/`, `benchmarks/`, and `notebooks/` so evaluation dependencies never bloat production containers or affect API latency. Optional build args `INSTALL_BROWSER=true` (Playwright Chromium) and `INSTALL_RERANKER=true` (PyTorch cross-encoder) default to `false` to keep EC2 RAM and image size low.
- **Process model:** Single Uvicorn worker (`--workers 1`) so Keras weights are loaded once per container; `INGESTION_WORKER=auto` runs the SQS consumer inside FastAPI lifespan (or set `INGESTION_WORKER=off` to split API and worker).
- **CI/CD:**
  - [deploy-ec2.yml](file:///Users/gg/Desktop/RAG/.github/workflows/deploy-ec2.yml): Push/PR to `main` → syntax check → Buildx `linux/amd64` build → push immutable `ec2-v<N>-amd64` tag to AWS ECR → SSH deploy to EC2 → verify `GET /health/live` → prune old images.
  - [eval.yml](file:///Users/gg/Desktop/RAG/.github/workflows/eval.yml): PR & scheduled offline evaluation → dataset validation → `pytest -q` → `python -m evaluation.cli run --component all` → upload JSON/Markdown/HTML report artifacts.
