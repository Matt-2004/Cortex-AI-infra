# Crawl4AI Extraction & Universal Multi-Domain Recommendation System

A modular Python backend combining:
1. **Crawl4AI Website Business Data Extractor** — crawls static and JS-rendered websites, filters network/RSC/JSON/HTML payloads, and outputs compact, clean business JSON.
2. **Universal Multi-Domain Recommendation System** (`recommendation/`) — ingests heterogeneous JSON from any website (courses, products, hotels, restaurants, services, memberships, and unseen custom entity types), builds multilingual **Voyage AI `voyage-4`** (`512`-dim) embeddings + BM25 sparse indexes, parses multilingual user constraints, runs strict metadata filtering + RRF hybrid retrieval + **`BAAI/bge-reranker-v2-m3`** cross-encoder reranking, and integrates with the 3-way intent router (`policy`, `recommendation`, `agentic`).

---

## System Architecture & Workflow

```text
User Query
   │
   ▼
[IntentDispatcher] (recommendation/intent_integration.py)
   ├── policy          ──► Existing Policy QA pipeline (preserved)
   ├── agentic         ──► Existing Agentic Action pipeline (preserved)
   └── recommendation  ──► [RecommendationPipeline] (recommendation/pipeline.py)
                              │
                              ├── 1. QueryParser (multilingual constraints + soft preferences)
                              ├── 2. FilterBuilder (SchemaRegistry validation; no LLM SQL)
                              ├── 3. Strict MetadataFilter (website isolation; NULL != match)
                              ├── 4. Hybrid Retrieval (Dense voyage-4 + Sparse BM25/FTS -> RRF top-50)
                              ├── 5. CrossEncoderReranker (BAAI/bge-reranker-v2-m3, calibrated logits, fallback)
                              ├── 6. FinalRanker (calibrated signals; missing attrs never penalized)
                              └── 7. Grounded Response Generator (source-grounded facts + relaxation hints)

Website URL ──► [WebCrawlerPipeline] (crawler.py) ──► Clean Processed JSON
                                                          │
                                                          ▼
                               [Universal Ingestion] (recommendation/ingestion/)
                                  ├── Normalizer (arbitrary nested JSON + SchemaRegistry)
                                  ├── Validator & Secret Scrubbing (Pydantic UniversalEntity)
                                  ├── Deduplicator (stable IDs across repeated crawls)
                                  ├── SemanticBuilder (clean natural text + content_hash)
                                  └── CachedEmbeddingService (voyage-4 + SQLite cache) ──► Postgres/pgvector or InMemory
```

## Project Layout

```text
web-crawl/
├── main.py, crawler.py, ...              # Crawl4AI website extraction pipeline
├── tests/                                # 46 crawler unit & Playwright integration tests
└── recommendation/
    ├── config.py                         # Configurable models, weights, storage, LLM settings
    ├── pipeline.py                       # End-to-end ingestion, indexing, recommendation, feedback
    ├── intent_integration.py             # 3-intent dispatcher (policy | recommendation | agentic)
    ├── api.py                            # FastAPI APIRouter & standalone FastAPI app
    ├── run_benchmark.py                  # CLI benchmark runner
    ├── schemas/                          # UniversalEntity, StructuredQuery, Response, SchemaRegistry
    ├── ingestion/                        # Normalizer, Validator, Deduplicator, SemanticBuilder
    ├── embeddings/                       # Voyage AI voyage-4 (512-dim), local sentence-transformers, SQLite cache + Hash fallback
    ├── query/                            # Multilingual QueryParser + schema-validated FilterBuilder
    ├── retrieval/                        # Strict MetadataFilter, DenseRetriever, SparseRetriever (BM25/FTS), RRF
    ├── ranking/                          # BAAI/bge-reranker-v2-m3 CrossEncoder + calibrated FinalRanker
    ├── storage/
    │   ├── migrations/001_initial_recommendation_schema.sql
    │   ├── repository.py                 # InMemoryRepository + PostgresRepository (parameterized psycopg)
    │   └── vector_store.py               # NumPy cosine vector store with model-version tracking
    ├── feedback/collector.py             # Click, rating, purchase, booking, thumbs feedback collector
    ├── training/                         # Optional bi-encoder (MNRL/Triplet) & reranker fine-tuning + hard negative mining
    ├── evaluation/                       # Precision@K, Recall@K, NDCG@K, MRR, Hit@K, CVR, Coverage, Latency + Benchmark
    └── tests/                            # Unit & integration tests for all recommendation phases
```

---

## Installation

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/crawl4ai-setup
```

---

## Usage

### 1. Crawl a website to structured JSON

```bash
.venv/bin/python main.py https://fit-lab-psi.vercel.app/courses \
  -o output_courses_processed.json \
  --raw-output output_courses_raw.json
```

### 2. Start the Recommendation FastAPI service

```bash
# Default (in-memory store + Voyage AI voyage-4 + BAAI/bge-reranker-v2-m3):
export VOYAGE_API_KEY="your-voyage-api-key"
export EMBED_DIM=512
.venv/bin/uvicorn recommendation.api:create_app --factory --port 8001

# Fast offline/dev mode (hash embeddings + lexical reranker):
REC_EMBED_BACKEND=hash REC_RERANKER_BACKEND=lexical \
  .venv/bin/uvicorn recommendation.api:create_app --factory --port 8001

# Production PostgreSQL + pgvector mode:
export REC_STORAGE_BACKEND=postgres
export REC_PG_DSN="postgresql://user:pass@host:5432/dbname"
.venv/bin/uvicorn recommendation.api:create_app --factory --port 8001
```

Apply the SQL migration in PostgreSQL:
```bash
psql "$REC_PG_DSN" -f recommendation/storage/migrations/001_initial_recommendation_schema.sql
```

### 3. API Endpoints

| Method & Path | Purpose |
| --- | --- |
| `GET /health` | Active embedding model/version and reranker status |
| `POST /recommendations/ingest` | Ingest Crawl4AI JSON or arbitrary nested website JSON |
| `POST /recommendations/index/reindex` | Regenerate versioned embeddings for a website or all sites |
| `POST /recommendations/query` | Run structured recommendation query (`sparse_only`, `dense_only`, `hybrid_rrf`, `hybrid_rerank`) |
| `POST /recommendations/feedback` | Log interaction / explicit feedback events |
| `GET /recommendations/feedback/summary` | Feedback counts by type |
| `GET /recommendations/entities` | List indexed entities (website- and type-scoped) |
| `DELETE /recommendations/entities/{id}` | Delete an entity (website-scoped) |
| `GET /recommendations/schemas` | Inspect registered Schema.org and dynamically discovered schemas |
| `POST /recommendations/evaluate` | Run the multi-domain evaluation benchmark |
| `POST /recommendations/route` | 3-intent router (`policy`, `recommendation`, `agentic`) |

### 4. Programmatic Python Usage

```python
import asyncio, json
from pathlib import Path
from recommendation.pipeline import RecommendationPipeline

pipeline = RecommendationPipeline()
data = json.loads(Path("output_courses_processed.json").read_text())
pipeline.ingest(data, website_id="fitlab")

resp = asyncio.run(
    pipeline.recommend(
        "Recommend a beginner muscle-building course under 2,000 baht.",
        website_id="fitlab",
        top_k=5,
    )
)
for item in resp.recommendations:
    print(item.name, item.price, item.ranking_score, item.explanation)
```

### 5. Run Evaluation Benchmark

```bash
# Deterministic offline baseline
.venv/bin/python -m recommendation.run_benchmark --embed-backend hash --reranker-backend lexical

# Full neural baseline (Voyage AI voyage-4 + BAAI/bge-reranker-v2-m3)
export VOYAGE_API_KEY="your-voyage-api-key"
.venv/bin/python -m recommendation.run_benchmark \
  --embed-backend voyage --embed-model voyage-4 \
  --reranker-backend cross_encoder --reranker-model BAAI/bge-reranker-v2-m3
```

### 6. Run All Tests

```bash
# Full crawler + recommendation test suite (63 tests)
.venv/bin/pytest -v

# Recommendation tests only (fast, <1s)
.venv/bin/pytest -v recommendation/tests/
```

---

## Known Limitations & Future Improvements

- **Live FX conversion**: Cross-currency strict budget filtering currently uses static reference rates; production deployments with volatile currencies should inject a live FX rate provider.
- **Unstructured/non-card HTML sites**: Websites without APIs, JSON-LD, or repeating card patterns benefit from opting into `--enable-llm` during crawling.
- **Cold-start reranker latency**: First-time loading of `BAAI/bge-reranker-v2-m3` (~2.2 GB) downloads model weights from HuggingFace and benefits from GPU (CUDA/MPS) or ONNX/int8 quantization in production, while `voyage-4` runs remotely via Voyage AI API with local SQLite caching.
- **Collaborative filtering**: Intentionally omitted until sufficient multi-user interaction volume is accumulated via `FeedbackCollector`; once collected, `recommendation/training/` supports domain-holdout bi-encoder & reranker fine-tuning before considering collaborative signals.
- **PostgreSQL live verification**: `PostgresRepository` and `001_initial_recommendation_schema.sql` implement full parameterized `psycopg` + `pgvector` + JSONB + FTS support, while automated CI tests run against `InMemoryRepository` when no live Postgres instance is configured.
