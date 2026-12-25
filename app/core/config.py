"""
config.py: every setting, read once from environment variables (.env is not loaded).

RECEIVES  environment variables (see README "Settings")
RETURNS   constants imported by the rest of the app; nothing here talks to a service
"""

import os
from pathlib import Path
from urllib.parse import quote, urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _env(*names: str, default: str | None = None) -> str | None:
    """First non-empty variable of `names`. Stray quotes from copy-pasting are removed."""
    for name in names:
        value = (os.getenv(name) or "").strip().strip('"').strip("'").strip()
        if value:
            return value
    return default


def _env_bool(*names: str, default: bool = False) -> bool:
    raw = _env(*names)
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes", "on")


def _env_int(*names: str, default: int) -> int:
    raw = _env(*names)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(*names: str, default: float) -> float:
    raw = _env(*names)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default

# Groq (answers)
GROQ_LLM_MODEL_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_LLM_MODEL = os.getenv("GROQ_LLM_MODEL") or "openai/gpt-oss-20b"

# Embeddings: Voyage AI
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")
VOYAGE_MODEL = os.getenv("VOYAGE_MODEL") or "voyage-4"
EMBED_DIM = int(os.getenv("EMBED_DIM") or 1024)  # 256, 512, 1024 or 2048; all chunks must use one size

# Postgres + pgvector (Render, shared with the backend).
# Reads the `Host` env var directly, e.g.:
#   Host=dpg-xxx.singapore-postgres.render.com;Port=5432;Database=...;Username=...;Password=...;
def _dsn_from_host(raw: str | None) -> tuple[str | None, str | None]:
    if not raw:
        return None, None
    if "://" in raw:
        return raw, urlsplit(raw).hostname
    parts = {}
    for i, item in enumerate(raw.split(";")):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            if i == 0:
                parts["host"] = item
            continue
        k, _, v = item.partition("=")
        parts[k.strip().lower()] = v.strip()
    host = parts.get("host") or parts.get("server")
    port = parts.get("port") or "5432"
    db = parts.get("database") or ""
    user = parts.get("username") or parts.get("user") or parts.get("user id") or ""
    pwd = parts.get("password") or ""
    sslmode = (parts.get("ssl mode") or parts.get("sslmode") or "require").lower()
    dsn = f"postgresql://{quote(user, safe='')}:{quote(pwd, safe='')}@{host}:{port}/{quote(db, safe='')}?sslmode={sslmode}"
    return dsn, host


PG_DSN, PG_HOST = _dsn_from_host(
    _env("Host", "HOST", "host", "PG_DSN", "DATABASE_URL", "ConnectionStrings__DefaultConnection")
)

# The backend's tables (EF Core migrations own them): documents are its rows, chunks are written
# here, one row per chunk, and every search is limited to one organization_id.
DOCUMENTS_TABLE = "public.documents"
CHUNKS_TABLE = "public.document_chunks"
TEXT_SEARCH_CONFIG = "english"   # Postgres full-text language for keyword search

# AWS. The variable names are the backend's (.NET sections S3:* and Sqs:*), so both services can
# share one set of settings. Without keys boto3 falls back to its usual chain (AWS_ACCESS_KEY_ID,
# ~/.aws, an IAM role).
S3_BUCKET = _env("S3__BucketName", "S3_BUCKET")
S3_REGION = _env("S3__Region", "AWS_REGION", default="ap-southeast-1")
S3_ACCESS_KEY_ID = _env("S3__AccessKeyId")
S3_SECRET_ACCESS_KEY = _env("S3__SecretAccessKey")
SQS_JOBS_QUEUE_URL = _env("Sqs__JobsQueueUrl", "SQS_JOBS_QUEUE_URL")
SQS_RESULTS_QUEUE_URL = _env("Sqs__ResultsQueueUrl", "SQS_RESULTS_QUEUE_URL")
SQS_REGION = _env("Sqs__Region", "AWS_REGION", default=S3_REGION)
SQS_ACCESS_KEY_ID = _env("Sqs__AccessKeyId")
SQS_SECRET_ACCESS_KEY = _env("Sqs__SecretAccessKey")

# Environment mode: "production" (default) or "local" / "development".
# Local pgvector file storage is ONLY enabled in local mode and never against Render Postgres.
APP_ENV = (_env("APP_ENV", default="production")).lower()
LOCAL_STORAGE_ENABLED = APP_ENV in ("local", "development", "dev") or (
    _env("LOCAL_FILE_STORAGE", default="false").lower() in ("1", "true", "yes", "on")
)
LOCAL_FILES_TABLE = "public.local_files"
ORGANIZATIONS_TABLE = "public.organizations"

# Ingestion worker (app/workers/ingestion.py): reads jobs from the jobs queue
# "auto" = run inside the API when SQS_JOBS_QUEUE_URL is set; "off" when it runs as its own process
INGESTION_WORKER = (_env("INGESTION_WORKER", default="auto")).lower()
WORKER_CONCURRENCY = int(_env("WORKER_CONCURRENCY", default="2"))         # jobs processed at once
WORKER_MAX_ATTEMPTS = int(_env("WORKER_MAX_ATTEMPTS", default="3"))       # tries for transient errors
WORKER_VISIBILITY_SECONDS = int(_env("WORKER_VISIBILITY_SECONDS", default="120"))  # renewed while working

# Ingestion
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
TEXT_FILE_TYPES = {".txt": "txt", ".md": "md"}
DOCX_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))  # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# Retrieval
# Confidence bands (measured with voyage-4 on ecommerce_policies.pdf across 7 languages:
# policy questions 0.52-0.64, off-topic questions <= 0.23, questions about the assistant <= 0.33):
#   < VERY_LOW_CONFIDENCE_SCORE                     -> skip rewrite, directly return irrelevant response
#   VERY_LOW_CONFIDENCE_SCORE .. REWRITE_CONFIDENCE_SCORE -> rewrite query from memory context & re-retrieve
#   >= REWRITE_CONFIDENCE_SCORE                     -> answer directly from retrieved passages
# After rewrite, retrieved passages still require confidence >= MIN_DENSE_SCORE to be considered relevant.
VERY_LOW_CONFIDENCE_SCORE = float(os.getenv("VERY_LOW_CONFIDENCE_SCORE", "0.24"))
MIN_DENSE_SCORE = float(os.getenv("MIN_DENSE_SCORE", "0.35"))
REWRITE_CONFIDENCE_SCORE = float(os.getenv("REWRITE_CONFIDENCE_SCORE", "0.50"))
# Measured in English, Thai, Chinese and Myanmar: greetings and questions about the assistant 0.60-0.95,
# real questions <= 0.56 ("can you help me return an item?").
ABOUT_SIMILARITY = float(os.getenv("ABOUT_SIMILARITY", "0.60"))

# In-memory conversation context (used for follow-up query rewriting and multi-turn answers)
MEMORY_MAX_TURNS = int(os.getenv("MEMORY_MAX_TURNS", "12"))        # messages (user + assistant) per session
MEMORY_MAX_SESSIONS = int(os.getenv("MEMORY_MAX_SESSIONS", "1000"))
MEMORY_TTL_SECONDS = int(os.getenv("MEMORY_TTL_SECONDS", "3600"))

# Answers
ASSISTANT_NAME = os.getenv("ASSISTANT_NAME", "the Cortex assistant")

# HTTP & Logging
API_HOST = _env("API_HOST", default="0.0.0.0")
API_PORT = _env_int("API_PORT", default=8000)
LOG_LEVEL = (_env("LOG_LEVEL", default="INFO") or "INFO").upper()

CORS_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS", "http://localhost:3000,http://localhost:5173"
    ).split(",")
    if o.strip()
]

# ── Intent Classification ───────────────────────────────────────────────────
INTENT_MODEL_PATH = Path(
    _env("INTENT_MODEL_PATH", default=str(REPO_ROOT / "Intent_classifier" / "intent_classifier.keras"))
)
INTENT_LABELS_PATH = Path(
    _env("INTENT_LABELS_PATH", default=str(REPO_ROOT / "Intent_classifier" / "intent_labels.json"))
)
INTENT_TRAINING_CSV_PATH = Path(
    _env("INTENT_TRAINING_CSV_PATH", default=str(REPO_ROOT / "Intent_classifier" / "training_data.csv"))
)
INTENT_MODEL_VERSION = _env("INTENT_MODEL_VERSION", default="intent-v1")
INTENT_PREPROCESSING_VERSION = _env("INTENT_PREPROCESSING_VERSION", default="char-ngram-1-4-v1")
INTENT_PROMPT_VERSION = _env("INTENT_PROMPT_VERSION", default="prompt-v1")
INTENT_CONFIG_VERSION = _env("INTENT_CONFIG_VERSION", default="cfg-v1")
INTENT_MODEL_DEVICE = (_env("INTENT_MODEL_DEVICE", default="cpu") or "cpu").lower()
INTENT_CONFIDENCE_THRESHOLD = _env_float("INTENT_CONFIDENCE_THRESHOLD", default=0.80)
INTENT_LLM_FALLBACK_ENABLED = _env_bool("INTENT_LLM_FALLBACK_ENABLED", default=True)
GROQ_INTENT_MODEL = _env("GROQ_INTENT_MODEL", "GROQ_LLM_MODEL", default=GROQ_LLM_MODEL)
INTENT_LLM_TIMEOUT_SECONDS = _env_float("INTENT_LLM_TIMEOUT_SECONDS", default=20.0)
INTENT_INIT_ON_STARTUP = _env_bool("INTENT_INIT_ON_STARTUP", default=True)
INTENT_REQUIRE_MODEL = _env_bool("INTENT_REQUIRE_MODEL", default=False)
INTENT_MAX_TEXT_LENGTH = _env_int("INTENT_MAX_TEXT_LENGTH", default=2000)

# ── Web Crawling (Crawl4AI) ─────────────────────────────────────────────────
CRAWL_TIMEOUT_SECONDS = _env_float("CRAWL_TIMEOUT_SECONDS", default=60.0)
CRAWL_PAGE_TIMEOUT_MS = _env_int("CRAWL_PAGE_TIMEOUT_MS", default=45_000)
CRAWL_MAX_CONCURRENT = max(1, _env_int("CRAWL_MAX_CONCURRENT", default=3))
CRAWL_MAX_DEPTH = max(0, _env_int("CRAWL_MAX_DEPTH", default=2))
CRAWL_MAX_PAGES = max(1, _env_int("CRAWL_MAX_PAGES", default=10))
CRAWL_MAX_HTML_CHARS = max(50_000, _env_int("CRAWL_MAX_HTML_CHARS", default=5_000_000))
CRAWL_RESPECT_ROBOTS_TXT = _env_bool("CRAWL_RESPECT_ROBOTS_TXT", default=True)
CRAWL_ALLOW_PRIVATE_NETWORKS = _env_bool("CRAWL_ALLOW_PRIVATE_NETWORKS", default=False)
CRAWL_HEADLESS = _env_bool("CRAWL_HEADLESS", default=True)
CRAWL_INIT_BROWSER_ON_STARTUP = _env_bool("CRAWL_INIT_BROWSER_ON_STARTUP", default=False)
CRAWL_REQUIRE_ENGINE = _env_bool("CRAWL_REQUIRE_ENGINE", default=False)
CRAWL_EXTRACTION_VERSION = _env("CRAWL_EXTRACTION_VERSION", default="crawl-v1")
CRAWL4_AI_BASE_DIRECTORY = _env("CRAWL4_AI_BASE_DIRECTORY", default="/tmp/cortex-crawl4ai")

# ── Recommendation Engine ───────────────────────────────────────────────────
# Automatically uses backend PostgreSQL + pgvector (`Host`) when configured, otherwise in-memory.
REC_STORAGE_BACKEND = (
    _env("REC_STORAGE_BACKEND", default="postgres" if PG_DSN else "memory") or "memory"
).lower()
REC_PG_DSN = _env("REC_PG_DSN") or (PG_DSN if REC_STORAGE_BACKEND == "postgres" else None)
REC_EMBED_BACKEND = (_env("REC_EMBED_BACKEND", default="auto") or "auto").lower()
REC_RERANKER_ENABLED = _env_bool("REC_RERANKER_ENABLED", default=True)
REC_RERANKER_BACKEND = (_env("REC_RERANKER_BACKEND", default="auto") or "auto").lower()
REC_CATALOG_VERSION = _env("REC_CATALOG_VERSION", default="cat-v1")
_rec_embed_cache_raw = _env("REC_EMBED_CACHE_PATH", default="/tmp/cortex-rec-cache/embeddings.sqlite")
REC_EMBED_CACHE_PATH = Path(_rec_embed_cache_raw) if _rec_embed_cache_raw else None
_rec_bootstrap_raw = _env("REC_BOOTSTRAP_DATA_PATH")
REC_BOOTSTRAP_DATA_PATH = Path(_rec_bootstrap_raw) if _rec_bootstrap_raw else None
REC_BOOTSTRAP_WEBSITE_ID = _env("REC_BOOTSTRAP_WEBSITE_ID")

# ── Universal Website Ingestion ─────────────────────────────────────────────
INGESTION_MAX_CONCURRENT_JOBS = max(1, _env_int("INGESTION_MAX_CONCURRENT_JOBS", default=2))
REQUIRE_TENANT_AUTH = _env_bool("REQUIRE_TENANT_AUTH", default=False)
# Auto-create dedicated AI tables (`rec_*`, `ing_*`) with IF NOT EXISTS on startup.
# Never modifies backend-owned tables (`public.documents`, `public.document_chunks`, etc.).
AUTO_CREATE_AI_TABLES = _env_bool("AUTO_CREATE_AI_TABLES", default=True)

# ── HTTP Rate Limiting ──────────────────────────────────────────────────────
RATE_LIMIT_ENABLED = _env_bool("RATE_LIMIT_ENABLED", default=True)
RATE_LIMIT_WINDOW_SECONDS = max(1, _env_int("RATE_LIMIT_WINDOW_SECONDS", default=60))
RATE_LIMIT_CRAWL_PER_MINUTE = max(1, _env_int("RATE_LIMIT_CRAWL_PER_MINUTE", default=10))
RATE_LIMIT_AI_PER_MINUTE = max(1, _env_int("RATE_LIMIT_AI_PER_MINUTE", default=60))
RATE_LIMIT_DEFAULT_PER_MINUTE = max(1, _env_int("RATE_LIMIT_DEFAULT_PER_MINUTE", default=120))

# ── Redis Cache (Centralized & Configurable) ────────────────────────────────
REDIS_URL = _env("REDIS_URL")
REDIS_ENABLED = _env_bool("REDIS_ENABLED", default=bool(REDIS_URL))
REDIS_MAX_CONNECTIONS = _env_int("REDIS_MAX_CONNECTIONS", default=50)
REDIS_CONNECT_TIMEOUT = _env_float("REDIS_CONNECT_TIMEOUT", default=2.0)
REDIS_SOCKET_TIMEOUT = _env_float("REDIS_SOCKET_TIMEOUT", "REDIS_SOCKET_TIMEOUT_SECONDS", default=2.0)
REDIS_SOCKET_TIMEOUT_SECONDS = REDIS_SOCKET_TIMEOUT
REDIS_SSL_CERT_REQS = _env("REDIS_SSL_CERT_REQS")
REDIS_FAILURE_COOLDOWN_SECONDS = _env_float("REDIS_FAILURE_COOLDOWN_SECONDS", default=5.0)

CACHE_INTENT_ENABLED = _env_bool("CACHE_INTENT_ENABLED", default=True)
CACHE_INTENT_TTL = _env_int("CACHE_INTENT_TTL", "INTENT_CACHE_TTL_SECONDS", default=86400)
INTENT_CACHE_TTL_SECONDS = CACHE_INTENT_TTL

CACHE_CRAWL_ENABLED = _env_bool("CACHE_CRAWL_ENABLED", default=True)
CACHE_CRAWL_TTL = _env_int("CACHE_CRAWL_TTL", "CRAWL_CACHE_TTL_SECONDS", default=21600)
CRAWL_CACHE_TTL_SECONDS = CACHE_CRAWL_TTL

CACHE_ENTITY_ENABLED = _env_bool("CACHE_ENTITY_ENABLED", default=True)
CACHE_ENTITY_TTL = _env_int("CACHE_ENTITY_TTL", default=86400)

CACHE_EMBEDDING_ENABLED = _env_bool("CACHE_EMBEDDING_ENABLED", default=True)
CACHE_EMBEDDING_TTL = _env_int("CACHE_EMBEDDING_TTL", default=172800)

CACHE_RERANK_ENABLED = _env_bool("CACHE_RERANK_ENABLED", default=True)
CACHE_RERANK_TTL = _env_int("CACHE_RERANK_TTL", default=86400)

CACHE_RECOMMENDATION_ENABLED = _env_bool("CACHE_RECOMMENDATION_ENABLED", default=True)
CACHE_RECOMMENDATION_TTL = _env_int("CACHE_RECOMMENDATION_TTL", default=300)

CACHE_TTL_JITTER_RATIO = _env_float("CACHE_TTL_JITTER_RATIO", default=0.05)
CACHE_MAX_VALUE_BYTES = _env_int("CACHE_MAX_VALUE_BYTES", default=524_288)  # 512 KB cap
CACHE_LOCK_TTL_MS = _env_int("CACHE_LOCK_TTL_MS", default=30_000)
CACHE_LOCK_WAIT_TIMEOUT_SECONDS = _env_float("CACHE_LOCK_WAIT_TIMEOUT_SECONDS", default=10.0)
CACHE_MAX_FALLBACK_CONCURRENCY = max(1, _env_int("CACHE_MAX_FALLBACK_CONCURRENCY", default=8))

CACHE_POLICIES: dict[str, dict[str, object]] = {
    "intent": {"enabled": CACHE_INTENT_ENABLED, "ttl": CACHE_INTENT_TTL},
    "crawl": {"enabled": CACHE_CRAWL_ENABLED, "ttl": CACHE_CRAWL_TTL},
    "entity": {"enabled": CACHE_ENTITY_ENABLED, "ttl": CACHE_ENTITY_TTL},
    "embedding": {"enabled": CACHE_EMBEDDING_ENABLED, "ttl": CACHE_EMBEDDING_TTL},
    "rerank": {"enabled": CACHE_RERANK_ENABLED, "ttl": CACHE_RERANK_TTL},
    "recommendation": {"enabled": CACHE_RECOMMENDATION_ENABLED, "ttl": CACHE_RECOMMENDATION_TTL},
}
