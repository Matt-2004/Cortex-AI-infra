# Cortex AI Infrastructure

Unified Python FastAPI AI service for **Cortex**, integrating:

1. **Multilingual Intent Classification** (`POST /api/v1/intent/classify`, `intent_classification/`)
   - 5-stage cascading classifier: context & language detection → deterministic multilingual rules & out-of-domain guard (blocks code-generation / off-topic prompts in `<1 ms`) → Keras character 1–4 gram (`0.45`) + Voyage AI `voyage-4` semantic fusion (`0.55`, `semantic_relevance_floor = 0.40`) → `>= 0.80` confidence gate → Groq no-thinking LLM fallback (`openai/gpt-oss-20b`).
   - Supports English, Thai, Chinese, and Burmese with trained labels `["policy questions", "recommendation system", "agent"]`.
2. **Universal Website Ingestion Pipeline** (`POST /api/v1/websites/ingest`, `website_ingestion/`)
   - **Crawl once, classify multi-label, index separately, retrieve by intent.**
   - Accepts only a website URL (`HTTP 202`), runs SSRF validation, discovers pages (`robots.txt`, sitemaps, nav/footer, internal links), extracts content with the **Hybrid Crawler** (fast async `httpx` → optional Crawl4AI/Playwright when `INSTALL_BROWSER=true`, or public JSON API probe fallback for SPAs), and routes each page to:
     - **Recommendation Entities** → normalized, deduplicated, embedded with `voyage-4` (512-dim) → PostgreSQL `rec_entities`.
     - **Policy & FAQ Documents** → heading-aware semantic chunks (~400 tokens, 75 overlap) embedded with `voyage-4` (512-dim) → PostgreSQL `ing_documents` & `ing_document_chunks`.
   - Supports ETag/`content_hash` incremental refreshes (`POST /api/v1/websites/{website_id}/refresh`).
3. **Multi-Domain Recommendation Engine** (`POST /api/v1/recommendations/*`, `web_crawl/recommendation/`)
   - Query parser (price, currency, rating, category, entity type) → strict hard filters (never silently relaxed) → **single pooled `pg8000` query** (`list_entities_with_vectors`) → in-memory cosine similarity (reuses Intent's Voyage query vector with 0 extra Voyage calls) + stop-word-filtered BM25 → Reciprocal Rank Fusion → relevance cutoff (`REC_MIN_DENSE_SCORE = 0.45` prevents unrelated catalog results) → calibrated multi-signal ranker.
   - Automatic Groq explanation localization for non-English queries (`th`, `zh`, `my`, etc.) with `0 ms` overhead on English queries.
4. **Hybrid Policy RAG & SQS/S3 Document Ingestion** (`POST /policy/stream`, `/documents`, `app/workers/ingestion.py`)
   - Consumes `document.ingest` jobs from AWS SQS, downloads `.pdf`/`.docx`/`.txt`/`.md` from S3, chunks & embeds with `voyage-4`, writes to backend-owned `public.document_chunks`, and reports `ingestion.started` / `ingestion.succeeded` / `ingestion.failed`.
   - Serves organization-scoped and website-scoped hybrid dense + sparse RAG with code stripping and grounded multilingual citations.
5. **Unified AI Orchestration & Streaming** (`POST /api/v1/ai/process` & `POST /api/v1/ai/process/stream`)
   - Runs Intent Classification first, reuses its `voyage-4` query vector across downstream pipelines, and routes:
     - `policy questions` → Policy RAG (streams `sources` → `token` → `done` on `/process/stream`)
     - `recommendation system` → Recommendation Pipeline (`rec_entities`)
     - `agent` → explicit `status: "not_implemented"` placeholder
6. **Production Hardening & Operations**
   - Pure-Python `pg8000` bounded connection pool (avoids Linux x86_64 TensorFlow + `libpq` `SIGABRT` conflicts and reuses TLS connections to Postgres).
   - Tiered in-memory per-tenant / per-IP HTTP rate limiting (`app/core/rate_limit.py`).
   - Optional centralized async Redis caching (`infrastructure/cache/`, `REDIS_ENABLED=false` by default in production).
   - Automated **GitHub Actions → AWS ECR (immutable `ec2-v<N>-amd64` tags) → EC2** CI/CD ([deploy-ec2.yml](file:///Users/gg/Desktop/RAG/.github/workflows/deploy-ec2.yml)).

---

## Project Layout

Runtime packages are strictly separated from tests, benchmarks, notebooks, and diagrams:

```text
.
├── app/                         # FastAPI HTTP layer, lifespan, services, repositories, SQS worker
│   ├── main.py                  # App factory, CORS, rate limiter, X-Request-ID, error handlers
│   ├── lifespan.py              # Process-scoped AppContainer startup & shutdown (closes pg8000 pool)
│   ├── dependencies.py          # FastAPI Depends() providers & tenant resolution
│   ├── core/                    # config.py, clients.py, aws.py, errors.py, logs.py, rate_limit.py
│   ├── repositories/            # database.py, chunks.py, files.py, queues.py, cache.py
│   ├── schemas/                 # Pydantic request/response contracts (ai, chat, crawl, health, intent, recommendation, websites)
│   ├── services/                # intent_service, crawl_service, recommendation_service, website_ingestion_service, ai_service, chat/, documents/, retrieval/
│   ├── routers/                 # health.py, chat.py, documents.py, v1/ (ai, crawl, intent, jobs, recommendations, websites)
│   └── workers/                 # ingestion.py (SQS document.ingest consumer & 3-state publisher)
├── intent_classification/       # 5-stage multilingual intent classifier package
├── Intent_classifier/           # Runtime model artifacts ONLY (intent_classifier.keras, intent_labels.json, training_data.csv)
├── web_crawl/                   # Hybrid crawler (httpx + optional Crawl4AI) & recommendation engine
│   └── recommendation/          # Query parser, retrievers, ranker, schemas, pg8000 pooled repository & migrations
├── website_ingestion/           # Universal website discovery, page classifier, dual entity/doc pipelines & migrations
├── infrastructure/cache/        # Optional centralized async Redis cache service, Lua locks, metrics
│
├── tests/                       # Unified test suite (pytest testpaths = ["tests"])
│   ├── conftest.py              # Shared app/service/Redis test fixtures
│   ├── fixtures/                # Multi-domain website fixtures & fitlab_courses_processed.json
│   ├── unit/                    # Unit tests (app services, latency, SSE streaming, web_crawl/, recommendation/, evaluation/)
│   └── integration/             # Lifespan, Website Ingestion API, Redis, and optional browser crawler tests
├── evaluation/                  # Modular AI Evaluation Framework (isolated from production Docker image)
│   ├── datasets/                # Versioned starter datasets (intent, crawling, retrieval, rag, recommendation, agentic, end_to_end)
│   ├── evaluators/              # Component, cache, E2E, agentic sandbox, and performance evaluators
│   ├── metrics/                 # Classification (sklearn/fallback), retrieval, RAG, recommendation, crawling, agentic, latency/cost
│   ├── judges/                  # Hardened LLM-as-a-Judge + human calibration
│   ├── observability/           # PII-scrubbed structured trace recorder + opt-in Langfuse export
│   ├── benchmarks/              # Comparative multi-configuration benchmark runner
│   ├── runners/                 # Orchestrator + baseline regression engine
│   ├── reports/                 # JSON, Markdown, and HTML report formatters
│   ├── config.py                # EvalConfig, CostLimits, JudgeConfig, RegressionRule
│   └── cli.py                   # `python -m evaluation.cli` entrypoint
├── benchmarks/                  # Legacy/standalone benchmark scripts
├── notebooks/                   # Research & training notebooks, plots, sample PDF
├── diagrams/                    # Editable Excalidraw architecture & flow diagrams (.excalidraw)
├── .github/workflows/           # deploy-ec2.yml (ECR->EC2) & eval.yml (PR/scheduled AI evaluation)
├── Dockerfile                   # Slim EC2 image (excludes evaluation/, tests/, notebooks/)
├── docker-compose.yaml          # Production Compose using Host PostgreSQL + pgvector
├── pyproject.toml
├── requirements.txt             # Production dependencies only
├── requirements-eval.txt        # Separate evaluation dependencies (scikit-learn, pytest, optional langfuse)
└── .env.example
```

---

## Setup & Running

### 1. Environment Configuration

Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):

```bash
cp .env.example .env
```

`app/core/config.py` reads process environment variables only (`Host` / `PG_DSN` / `DATABASE_URL`, `GROQ_API_KEY`, `VOYAGE_API_KEY`, `S3__*`, `Sqs__*`). Pass `--env-file .env` to `uvicorn` or Docker.

### 2. Run Directly with Python 3.12

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install "tensorflow>=2.18.0,<2.20.0"

# Run API + SQS worker
uvicorn app.main:app --host 0.0.0.0 --port 8000 --env-file .env

# Run API without consuming live SQS jobs
INGESTION_WORKER=off uvicorn app.main:app --reload --port 8000 --env-file .env
```

### 3. Run with Docker

```bash
# Slim EC2 image (default: httpx + public API probe crawler, no PyTorch reranker)
docker compose up --build

# Optional: enable Crawl4AI + Playwright Chromium for pure client-side JS SPAs
INSTALL_BROWSER=true docker compose up --build
```

> **Worker memory note:** `Dockerfile` defaults to `--workers 1` so TensorFlow weights are loaded once per container. Scale horizontally across containers when needed.

### 4. Automated Deployment (GitHub Actions → AWS ECR → EC2)

[deploy-ec2.yml](file:///Users/gg/Desktop/RAG/.github/workflows/deploy-ec2.yml) runs on pushes and Pull Requests targeting `main` (plus manual **Run workflow** with optional `install_browser` and `image_tag` inputs):

1. Compiles all runtime Python packages (`python -m compileall`).
2. Resolves the next immutable ECR tag (`ec2-v<N>-amd64`), builds `linux/amd64` with Buildx GHA layer cache, and pushes to ECR.
3. SSHs to EC2, pulls the new image, swaps the container using `/home/ubuntu/.env` (or `EC2_ENV_FILE`), waits for `GET /health/live` to return `200`, and prunes old images.

Required GitHub Repository Secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `ECR_REPOSITORY`, `EC2_HOST`, `EC2_USER`, `EC2_SSH_KEY` (optional: `EC2_CONTAINER_NAME`, `EC2_ENV_FILE`).

### 5. Standalone Module Execution

```bash
# Standalone intent classifier CLI
python -m intent_classification "Can you recommend noise-canceling headphones under $150?"

# Standalone web crawler CLI
python -m web_crawl https://example.com/products -o output.json
```

---

## API Reference & Examples

### Health & Observability

| Route | Purpose |
|---|---|
| `GET /health` | Liveness check (`{"status": "ok"}`) |
| `GET /health/live` | Container/EC2 liveness probe (`{"status": "alive"}`) |
| `GET /health/ready` | Component readiness (`fastapi`, `intent_model`, `web_crawler`, `redis_cache`, `llm_fallback`) |
| `GET /health/cache` | Redis status, `CACHE_POLICIES`, and cache metrics (when `REDIS_ENABLED=true`) |

### Unified AI Chat (`POST /api/v1/ai/process` & `POST /api/v1/ai/process/stream`)

**JSON response (`POST /api/v1/ai/process`):**
```bash
curl -X POST http://localhost:8000/api/v1/ai/process \
  -H "Content-Type: application/json" \
  -H "X-Tenant-Id: acme" \
  -d '{
    "message": "Recommend a beginner strength training course under $100",
    "website_id": "fitlab"
  }'
```

**Streaming SSE (`POST /api/v1/ai/process/stream`):**
- Emits `event: intent` immediately after classification.
- For **Policy RAG** (crawled website or org uploads): streams `event: sources`, live `event: token` chunks, and `event: done`.
- For **Recommendation / Agentic / Clarification**: emits `event: result` and `event: done`.

```bash
curl -N -X POST http://localhost:8000/api/v1/ai/process/stream \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -H "X-Tenant-Id: acme" \
  -d '{
    "message": "What is your refund policy?",
    "website_id": "fitlab"
  }'
```

### Universal Website Ingestion (`/api/v1/websites/*` & `/api/v1/jobs/*`)

| Route | Method | Description |
|---|---|---|
| `/api/v1/websites/ingest` | `POST` (`202`) | Submit `{"url": "https://example.com"}` for async discovery → dual-index ingestion |
| `/api/v1/websites/{website_id}` | `GET` | Website metadata, language, index versions, statistics, capabilities |
| `/api/v1/websites/{website_id}/status` | `GET` | Live job status, coverage counts, and readiness (`recommendation`, `policy_question`, `agentic: false`) |
| `/api/v1/websites/{website_id}/entities` | `GET` | Indexed recommendation entities (`?entity_type=...`) |
| `/api/v1/websites/{website_id}/documents` | `GET` | Indexed policy documents (`?include_chunks=true`) |
| `/api/v1/websites/{website_id}/refresh` | `POST` (`202`) | Incremental refresh (skips unchanged pages via `content_hash`/ETag) |
| `/api/v1/jobs/{job_id}` | `GET` | Background ingestion job status and diagnostics |
| `/api/v1/jobs/{job_id}/cancel` | `POST` | Request cooperative job cancellation |

### Direct Module Endpoints

| Route | Method | Description |
|---|---|---|
| `/api/v1/intent/classify` | `POST` | Direct 5-stage multilingual intent classification |
| `/api/v1/crawl` | `POST` | Direct SSRF-protected single-URL extraction |
| `/api/v1/crawl/ingest` | `POST` | Single-URL crawl + recommendation entity ingestion |
| `/api/v1/recommendations/ingest` | `POST` | Direct catalog JSON ingestion into `rec_entities` |
| `/api/v1/recommendations/query` | `POST` | Direct hybrid recommendation query |
| `/api/v1/recommendations/entities` | `GET` / `DELETE /{id}` | List or delete indexed entities |
| `/policy/stream` | `POST` | Organization-scoped uploaded-document RAG SSE stream |
| `/documents` | `GET` / `POST /{id}` / `DELETE /{id}` | Manage organization document chunks (`public.document_chunks`) |

---

## Testing, AI Evaluation & Benchmarking

All tests live under `tests/` and the modular AI Evaluation Framework lives under `evaluation/` (completely excluded from the production Docker image via `.dockerignore`).

```bash
# Optional evaluation dependencies (kept separate from production requirements.txt)
pip install -r requirements-eval.txt

# Syntax check across runtime + evaluation packages
python -m compileall -q app infrastructure intent_classification web_crawl website_ingestion evaluation

# Run full unified test suite (unit + integration + evaluation framework tests)
pytest -q

# Validate all versioned evaluation datasets (schema, duplicates, train/eval leakage)
python -m evaluation.cli validate-datasets

# Run component or full evaluation (generates JSON, Markdown & HTML reports in evaluation/reports/artifacts/)
python -m evaluation.cli run --component intent
python -m evaluation.cli run --component crawling
python -m evaluation.cli run --component retrieval
python -m evaluation.cli run --component rag
python -m evaluation.cli run --component recommendation
python -m evaluation.cli run --component all

# Run comparative multi-configuration benchmarks (retrieval, recommendation, crawling, intent)
python -m evaluation.cli benchmark --component retrieval

# Compare baseline vs candidate reports (exits non-zero on critical regression)
python -m evaluation.cli compare --baseline v1 --candidate v2
```

### Extending the Evaluation Framework
- **Add new test cases:** Append validated `EvalCase` entries to `evaluation/datasets/<component>/v1.json` (tag `"source": "human_reviewed"` for human-verified ground truth vs `"synthetic"`), then run `python -m evaluation.cli validate-datasets`.
- **Add a new evaluator:** Subclass `BaseEvaluator` in `evaluation/evaluators/`, register it in `EvaluationOrchestrator._build_evaluator()`, and add unit tests in `tests/unit/evaluation/`.
- **CI/CD Evaluation:** [.github/workflows/eval.yml](file:///Users/gg/Desktop/RAG/.github/workflows/eval.yml) runs dataset validation, pytest, and offline evaluation on every PR targeting `main` and weekly on schedule, uploading JSON/Markdown/HTML reports as artifacts.

---

## Architecture Diagrams

See [Architecture.md](file:///Users/gg/Desktop/RAG/Architecture.md) and editable Excalidraw diagrams in [diagrams/](file:///Users/gg/Desktop/RAG/diagrams):
- [01-full-system-architecture.excalidraw](file:///Users/gg/Desktop/RAG/diagrams/01-full-system-architecture.excalidraw)
- [02-website-ingestion-flow.excalidraw](file:///Users/gg/Desktop/RAG/diagrams/02-website-ingestion-flow.excalidraw)
- [03-user-chat-flow.excalidraw](file:///Users/gg/Desktop/RAG/diagrams/03-user-chat-flow.excalidraw)
