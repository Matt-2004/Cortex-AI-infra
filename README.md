# Cortex AI Infrastructure

Unified Python FastAPI AI service for Cortex, integrating:

1. **Hybrid Policy RAG & Document Ingestion** (`POST /policy/stream`, `/documents`, SQS/S3 worker) — organization-scoped pgvector + full-text hybrid search with Voyage AI (`voyage-4`) and Groq streaming answers.
2. **Multilingual Intent Classification** (`POST /api/v1/intent/classify`, `intent_classification/`) — 5-stage cascading classifier (context resolution → multilingual rule guards → Keras character 1–4 gram + `voyage-4` semantic fusion → `>= 0.80` confidence gate → Groq no-thinking LLM fallback) supporting English, Thai, Chinese, and Burmese with trained labels `["policy questions", "recommendation system", "agent"]`.
3. **Universal Web Crawling & Extraction** (`POST /api/v1/crawl`, `web_crawl/`) — SSRF-hardened asynchronous Crawl4AI pipeline with lifespan-managed shared browser reuse, bounded concurrency, deterministic JSON-LD/RSC/API/HTML extraction, and independent HTTP/soft-404/auth validation.
4. **Universal Website Ingestion Pipeline** (`POST /api/v1/websites/ingest`, `website_ingestion/`) — **crawl once, process for multiple purposes, index separately, retrieve by intent**. Accepts only a website URL (`HTTP 202`), automatically runs SSRF-safe sitemap/nav/footer/pagination discovery with a prioritized crawl frontier and trap guards, converts pages into a Universal Intermediate Representation (`CrawlPageIR`), runs multi-label page classification (routing mixed pages to both pipelines), extracts dynamic entities (`rec_entities`) and verbatim heading-aware policy chunks (`ing_document_chunks`) via a shared Redis-cached embedding service, and supports ETag/`content_hash` incremental refreshes (`POST /api/v1/websites/{website_id}/refresh`).
5. **Unified AI Orchestration** (`POST /api/v1/ai/process`) — classifies intent first and routes:
   - `policy questions` → organization-scoped Policy RAG (`organizationId`) OR website-scoped ingested policy chunks (`website_id` from Universal Website Ingestion).
   - `recommendation system` → entity retrieval via `RecommendationService` (`rec_entities`).
   - `agent` → explicit `status: "not_implemented"` placeholder.
   - Crawling is never triggered automatically per user chat message.
6. **Centralized Asynchronous Redis Caching** (`infrastructure/cache/`) — single shared `redis.asyncio.ConnectionPool` per process, cache-aside pattern, `CACHE_MISS` sentinel safety, versioned SHA-256 keys (`cortex:{env}:{tenant}:{namespace}:{version}:{hash}`), per-module `CACHE_POLICIES` with TTL jitter, JSON + optional binary serialization, atomic Lua distributed locks with renewal watchdog + in-process SingleFlight stampede protection, bounded `SCAN` invalidation, request correlation IDs (`X-Request-ID`), and structured cache metrics (`GET /health/cache`).

---

## Architecture

```text
                        ┌───────────────────────────────────────────┐
                        │        FastAPI (app/main.py)              │
                        │  lifespan.py · dependencies.py · errors   │
                        └──────┬────────────┬────────────┬──────────┘
                               │            │            │
             ┌─────────────────┘            │            └──────────────────┐
             ▼                              ▼                               ▼
   /api/v1/intent/classify            /api/v1/crawl                /api/v1/ai/process
   app/services/intent_service.py   app/services/crawl_service.py  app/services/ai_service.py
             │                              │                        ├── policy -> RAG (chat/answer.py)
             ▼                              ▼                        ├── recommendation -> explicit interface
   intent_classification/             web_crawl/                     └── agentic -> explicit interface
   (Keras 3 + Voyage + Groq)        (Crawl4AI + SSRF)
             │                              │
             └──────────────┬───────────────┘
                            ▼
                 app/repositories/cache.py
               (Optional async Redis + dedup)

   Existing RAG & Ingestion (preserved):
     POST /policy/stream · GET/POST/DELETE /documents · SQS/S3 worker (app/workers/ingestion.py)
     GET /health · GET /health/live · GET /health/ready
```

---

## Project Layout

```text
.
├── app/
│   ├── main.py                  # FastAPI app factory, CORS, centralized error handlers, routers
│   ├── lifespan.py              # Process-scoped AppContainer startup & shutdown lifecycle
│   ├── dependencies.py          # FastAPI Depends() providers
│   ├── core/
│   │   ├── config.py            # Environment-driven settings (RAG, Intent, Crawl, Redis, SQS/S3)
│   │   ├── clients.py           # Lazy AsyncGroq & VoyageEmbedding proxies (no import-time I/O)
│   │   ├── aws.py               # Cached boto3 S3 and SQS clients
│   │   ├── errors.py            # ServiceError hierarchy (Validation, BlockedURL, Timeout, etc.)
│   │   └── logs.py              # "cortex" logger honoring LOG_LEVEL
│   ├── repositories/
│   │   ├── cache.py             # Async Redis cache, deterministic key builders, single-flight dedup
│   │   ├── database.py          # asyncpg + pgvector connection pool
│   │   ├── chunks.py            # Org-scoped pgvector/FTS SQL & transactional COPY
│   │   ├── files.py             # S3 object download with size guard
│   │   └── queues.py            # Idempotent SQS queue + DLQ bootstrap
│   ├── schemas/
│   │   ├── chat.py              # PolicyQuestion, ChatTurn
│   │   ├── intent.py            # IntentClassifyRequest, IntentClassifyResponse
│   │   ├── crawl.py             # CrawlRequest, CrawlOptions, CrawlResponse, CrawlMetadata
│   │   ├── ai.py                # AIProcessRequest, AIProcessResponse, PipelineExecutionResult
│   │   └── health.py            # LivenessResponse, ReadinessResponse, ComponentHealth
│   ├── services/
│   │   ├── intent_service.py    # IntentService (startup load, asyncio.to_thread, cache)
│   │   ├── crawl_service.py     # CrawlService (shared browser, semaphore, timeout, SSRF, cache)
│   │   ├── ai_service.py        # AIService (intent -> RAG / explicit unsupported pipelines)
│   │   ├── chat/                # Existing streaming RAG answer & memory services
│   │   ├── documents/           # Existing PDF/DOCX/TXT/MD ingestion & SQS job parser
│   │   └── retrieval/           # Existing hybrid search, query rewrite, code filter
│   ├── routers/
│   │   ├── health.py            # GET /health, GET /health/live, GET /health/ready
│   │   ├── chat.py              # POST /policy/stream
│   │   ├── documents.py         # GET/POST/DELETE /documents
│   │   └── v1/
│   │       ├── router.py        # /api/v1 router aggregation
│   │       ├── intent.py        # POST /api/v1/intent/classify
│   │       ├── crawl.py         # POST /api/v1/crawl
│   │       └── ai.py            # POST /api/v1/ai/process
│   └── workers/
│       └── ingestion.py         # SQS document ingestion consumer + 3-state publisher
├── infrastructure/
│   └── cache/
│       ├── __init__.py          # Centralized Redis caching public exports
│       ├── client.py            # Shared redis.asyncio.ConnectionPool manager & TLS support
│       ├── service.py           # CacheService: get/set/delete/exists/get_many/set_many/get_or_compute/SCAN
│       ├── keys.py              # Deterministic SHA-256 key builder (intent, crawl, future recommendation)
│       ├── policies.py          # Configurable CACHE_POLICIES, per-module switches & TTL jitter
│       ├── serializers.py       # JSON envelope (default) + zlib binary serializer + CACHE_MISS sentinel
│       ├── locks.py             # In-process SingleFlight + atomic Lua Redis DistributedLock & watchdog
│       └── metrics.py           # Structured JSON logging, X-Request-ID correlation & cache metrics
├── intent_classification/       # Extracted importable 5-stage intent classifier package
├── Intent_classifier/           # Trained Keras 3 bundle (.keras), intent_labels.json, training CSV
├── web_crawl/                   # Importable crawler + recommendation engine package
├── website_ingestion/           # Universal Website Ingestion pipeline (single-crawl, dual-index)
│   ├── schemas.py               # CrawlPageIR (UIR), DocumentSection, DocumentChunkRecord, Job/Website models
│   ├── frontier.py              # Prioritized CrawlFrontier with trap, calendar & pagination guards
│   ├── discovery.py             # URL-only website identity, robots/sitemap & categorized link discovery
│   ├── preprocessor.py          # Boilerplate dedup, markdown & deterministic content_hash builder
│   ├── page_classifier.py       # Hybrid multi-label page classifier + optional hardened LLM fallback
│   ├── entity_pipeline.py       # Dynamic entity discovery, HTML table extraction, listing+detail merge
│   ├── document_pipeline.py     # Verbatim policy extraction & heading-aware semantic chunker (400/75 tok)
│   ├── embeddings.py            # SharedEmbeddingService (Voyage / BGE-M3 / hash) with Redis caching
│   ├── storage.py               # BaseIngestionStore, InMemoryIngestionStore, PostgresIngestionStore (pgvector)
│   ├── pipeline.py              # End-to-end single-crawl dual-index & incremental refresh orchestrator
│   └── migrations/
│       └── 002_universal_ingestion_schema.sql
├── benchmarks/
│   ├── cache_benchmark.py       # Cold vs warm & 20-way concurrent stampede cache benchmark
│   └── ingestion_evaluation.py  # Ground-truth multi-domain ingestion & retrieval evaluation suite
├── tests/
│   ├── fixtures/websites.py     # 8 controlled multi-domain website fixtures with ground truth
│   ├── unit/                    # Fast unit tests (intent, crawl, cache, ingestion, AI, API)
│   └── integration/             # Lifespan, Website Ingestion API, Redis, Keras & Crawl4AI tests
├── Dockerfile
├── docker-compose.yaml
├── docker-compose.local.yaml
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Setup & Running Locally

### 1. Environment Configuration

Copy `.env.example` to `.env` and fill in your API keys / database URL:

```bash
cp .env.example .env
```

`app/core/config.py` reads process environment variables only (never loads `.env` implicitly). Pass `--env-file .env` to `uvicorn` or use `docker compose`.

### 2. Install Dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install "tensorflow>=2.18.0,<2.20.0"
```

### 3. Start the Unified FastAPI Service

```bash
# Safe local HTTP development (disables live SQS consumption):
INGESTION_WORKER=off uvicorn app.main:app --reload --port 8000 --env-file .env

# Production-like local run with SQS worker enabled:
uvicorn app.main:app --host 0.0.0.0 --port 8000 --env-file .env
```

### 4. Run with Docker Compose (Unified App + Private Redis)

```bash
# Production stack (API + private Redis + persistent read-only Intent_classifier mount):
docker compose up --build

# Local stack (API + Redis + local pgvector, disables live SQS worker):
docker compose -f docker-compose.yaml -f docker-compose.local.yaml up --build

# Optional CUDA GPU build:
TF_PACKAGE=tensorflow==2.18.0 INTENT_MODEL_DEVICE=gpu docker compose up --build
```

> **Worker memory note:** `Dockerfile` defaults to `--workers 1` because each FastAPI worker process loads its own TensorFlow model instance and shared Crawl4AI browser. Scale horizontally across containers or tune workers strictly according to container RAM.

### 5. Standalone Module Execution (Preserved)

Both AI packages remain directly runnable outside FastAPI:

```bash
# Standalone intent classifier CLI
python -m intent_classification "Can you recommend noise-canceling headphones under $150?"

# Standalone web crawler CLI
python -m web_crawl https://example.com/products -o output.json
```

---

## API Reference & Examples

### Health & Readiness

| Route | Purpose |
|---|---|
| `GET /health` | Backward-compatible liveness check (`{"status": "ok"}`) |
| `GET /health/live` | Process liveness probe (`{"status": "alive"}`) |
| `GET /health/cache` | Live Redis connectivity, configured `CACHE_POLICIES`, Redis memory stats, and cache metrics (`hits`, `misses`, `hit_ratio`, `redis_latency_ms`, `lock_contentions`, `duplicates_prevented`, `model_inferences_avoided`, `crawls_avoided`) |
| `GET /health/ready` | Component readiness (`fastapi`, `intent_model`, `web_crawler`, `redis_cache`, `llm_fallback`). Optional Redis degradation returns HTTP `200` with `"status": "degraded"`; unavailable required components return HTTP `503`. |

### `POST /api/v1/intent/classify`

Request:
```bash
curl -X POST http://localhost:8000/api/v1/intent/classify \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Can you recommend affordable running shoes?",
    "context": null
  }'
```

Response (`200 OK`):
```json
{
  "intent": "recommendation system",
  "canonical_intent": "recommendation",
  "confidence": 0.95,
  "model_version": "intent-v1",
  "fallback_used": false,
  "stage": "rule_based",
  "language": "en",
  "message": "recommendation system",
  "scores": null,
  "cached": false
}
```

> `intent` preserves the exact trained label from `Intent_classifier/intent_labels.json` (`"policy questions"`, `"recommendation system"`, `"agent"`, or `null` when clarification is needed). `canonical_intent` provides the normalized routing key (`"policy"`, `"recommendation"`, `"agentic"`, or `null`).

### `POST /api/v1/crawl` & `POST /api/v1/crawl/ingest`

- `POST /api/v1/crawl` crawls and extracts structured JSON using Crawl4AI when installed, or automatically falls back to a lightweight SSRF-safe `httpx` crawler (no Playwright required for static/SSR/Next.js HTML pages).
- `POST /api/v1/crawl/ingest` runs the full **development URL → Crawl → Embed → Vector DB** pipeline:
  1. Crawls the URL with SSRF protection.
  2. Embeds extracted products/entities into `rec_entities` (PostgreSQL + pgvector when `REC_STORAGE_BACKEND=postgres`, as configured in `docker-compose.local.yaml`).
  3. In local dev mode (`APP_ENV=local`) when `organizationId` is supplied, also chunks and embeds the page's policy prose into local `public.document_chunks` (production file ingestion via AWS SQS + S3 remains unchanged).

```bash
curl -X POST http://localhost:8000/api/v1/crawl/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://example.com/products",
    "website_id": "fitlab",
    "organizationId": "00000000-0000-0000-0000-000000000001",
    "index_products": true,
    "index_policy": true
  }'
```

Request (`POST /api/v1/crawl`):
```bash
curl -X POST http://localhost:8000/api/v1/crawl \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://example.com/products",
    "options": {
      "capture_network_requests": true,
      "scan_full_page": true,
      "force_refresh": false
    }
  }'
```

Response (`200 OK`):
```json
{
  "success": true,
  "url": "https://example.com/products",
  "final_url": "https://example.com/products",
  "status_code": 200,
  "crawl_status": "success",
  "data": {
    "source_url": "https://example.com/products",
    "final_url": "https://example.com/products",
    "http_status": 200,
    "crawl_status": "success",
    "page_metadata": {"title": "Products"},
    "main_content": {"title": "Products", "headings": [], "text": "...", "tables": []},
    "extracted_entities": [],
    "relevant_internal_links": [],
    "useful_api_responses": [],
    "extraction_method": "deterministic:html_main_content",
    "warnings": [],
    "errors": []
  },
  "metadata": {
    "cached": false,
    "extraction_version": "crawl-v1",
    "extraction_method": "deterministic:html_main_content",
    "entity_count": 0,
    "api_response_count": 0,
    "pages_crawled": 1,
    "duration_ms": 1240.5,
    "warnings": []
  }
}
```

Error status codes: `422` invalid URL/body, `403` SSRF-blocked host/IP/redirect or `robots.txt` block, `504` crawl timeout, `502` upstream website HTTP/network/browser error.

### `POST /api/v1/ai/process`

Request:
```bash
curl -X POST http://localhost:8000/api/v1/ai/process \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Can you recommend a beginner fitness course?",
    "website_id": "fitlab",
    "website_url": null,
    "context": null
  }'
```

- **Recommendation Routes (`/api/v1/recommendations`)**:
  - `POST /api/v1/recommendations/ingest` — ingest product/course catalog JSON or Crawl4AI output per `website_id` (auto-invalidates stale recommendation cache).
  - `POST /api/v1/recommendations/query` — direct hybrid product retrieval + reranking with Redis cache-aside.
  - `GET /api/v1/recommendations/entities` & `DELETE /api/v1/recommendations/entities/{entity_id}` — inspect or remove indexed entities.

Response (`200 OK` — Recommendation routed to `recommendation_pipeline`):
```json
{
  "status": "completed",
  "intent": {
    "intent": "recommendation system",
    "canonical_intent": "recommendation",
    "confidence": 0.95,
    "model_version": "intent-v1",
    "fallback_used": false,
    "stage": "rule_based",
    "language": "en",
    "message": "recommendation system",
    "scores": null,
    "cached": false
  },
  "pipeline": {
    "pipeline": "recommendation_pipeline",
    "status": "completed",
    "implemented": true,
    "message": null,
    "data": {
      "query": "Can you recommend a beginner fitness course?",
      "website_id": "fitlab",
      "recommendations": [],
      "cached": false
    }
  },
  "crawl": null,
  "website_id": "fitlab"
}
```

- When intent is `"policy questions"` and `organizationId` (UUID) is supplied, `AIService` executes the live tenant-isolated Policy RAG pipeline and returns `status: "completed"` with `answer` and `sources`.
- When intent is `"recommendation system"`, `AIService` executes `RecommendationService.recommend(...)` for `website_id` and returns ranked grounded products/items.
- When intent is `"agent"`, `AIService` returns `status: "not_implemented"` (`implemented: false`).
- Crawling is **never** triggered automatically per chat message; pass `"crawl": true` alongside `"website_url"` only for explicit onboarding or refresh requests.

### Universal Website Ingestion API (`/api/v1/websites/*` & `/api/v1/jobs/*`)

Submit **only a website URL** to automatically discover relevant pages, classify them (multi-label), extract normalized recommendation entities (`rec_entities`) and verbatim policy chunks (`ing_document_chunks`), and expose real-time progress and capability readiness. All endpoints enforce strict tenant isolation via the `X-Tenant-Id` header.

| Route | Method | Description |
|---|---|---|
| `/api/v1/websites/ingest` | `POST` (`202`) | Accept `{"url": "https://example.com"}` and schedule background discovery → dual-index ingestion |
| `/api/v1/websites/{website_id}` | `GET` | Full website metadata, language, versions, statistics, and capabilities |
| `/api/v1/websites/{website_id}/status` | `GET` | Ingestion progress, coverage counts, and per-capability readiness (`recommendation`, `policy_question`, `agentic: false`) |
| `/api/v1/websites/{website_id}/entities` | `GET` | List indexed recommendation entities (`?entity_type=...`) |
| `/api/v1/websites/{website_id}/documents` | `GET` | List indexed policy/informational documents (`?include_chunks=true`) |
| `/api/v1/websites/{website_id}/refresh` | `POST` (`202`) | Schedule an ETag/`content_hash` incremental refresh (reprocesses only changed pages; preserves records on transient `5xx`; prunes confirmed `404`/`410`; invalidates dependent Redis caches) |
| `/api/v1/jobs/{job_id}` | `GET` | Inspect background job status, stage, statistics, warnings, and errors |
| `/api/v1/jobs/{job_id}/cancel` | `POST` | Request cooperative cancellation of an active ingestion job |

```bash
# 1. Onboard a website with URL only (returns HTTP 202 with website_id + job_id)
curl -X POST http://localhost:8000/api/v1/websites/ingest \
  -H "Content-Type: application/json" \
  -H "X-Tenant-Id: acme" \
  -d '{"url": "https://example.com"}'

# 2. Check status & capability readiness
curl http://localhost:8000/api/v1/websites/<website_id>/status -H "X-Tenant-Id: acme"

# 3. Ask either a policy question OR a product recommendation using the same website_id
curl -X POST http://localhost:8000/api/v1/ai/process \
  -H "Content-Type: application/json" \
  -H "X-Tenant-Id: acme" \
  -d '{"message": "What is your return policy?", "website_id": "<website_id>"}'
```

### Existing RAG & Knowledge Base Endpoints (Preserved)

| Route | Purpose |
|---|---|
| `POST /policy/stream` | Organization-scoped hybrid RAG streaming SSE (`sources` → `token` → `done`) |
| `GET /documents?organization_id=<uuid>` | List indexed document chunks for an organization |
| `POST /documents/{document_id}` | Direct re-index upload (`.pdf`, `.docx`, `.txt`, `.md`, max 50 MB) |
| `DELETE /documents/{document_id}` | Delete chunks for a document (`204` or `404`) |

---

## Centralized Redis Caching

### Key Naming Convention

All cached keys use SHA-256 fingerprints and never store raw user queries in Redis keys:

```text
cortex:{environment}:{tenant}:{namespace}:{version}:{sha256_fingerprint}
```

- **Active namespaces**: `intent` (default TTL `86400s`), `crawl` (default TTL `21600s`).
- **Reserved future namespaces** (ready in `CacheKeyBuilder` without changing Redis infrastructure): `query`, `embedding` (`172800s`), `retrieval`, `rerank` (`86400s`), `recommendation` (`300s`), `entity` (`86400s`). Permanent entity embeddings stay in PostgreSQL/pgvector.

### Testing, Evaluation & Benchmarking

```bash
# Syntax verification
python -m compileall -q app infrastructure intent_classification web_crawl website_ingestion benchmarks

# Full offline unit + API integration test suite (110+ tests)
pytest tests/ web_crawl/tests/test_url_validator.py web_crawl/tests/test_response_validator.py web_crawl/tests/test_network_and_parsers.py web_crawl/recommendation/tests/ -v

# Ground-truth evaluation across 8 multi-domain controlled website fixtures
python -m benchmarks.ingestion_evaluation

# Live Redis integration test (with Docker Redis running locally)
docker compose -f docker-compose.yaml -f docker-compose.local.yaml up -d redis
REDIS_TEST_URL=redis://127.0.0.1:6379/15 pytest tests/integration/test_redis_integration.py -v

# Cold-vs-warm & 20-way concurrent stampede cache benchmark
python -m benchmarks.cache_benchmark
```
