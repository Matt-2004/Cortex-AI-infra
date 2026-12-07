"""
config.py: every setting, read once from environment variables (.env is not loaded).

RECEIVES  environment variables (see README "Settings")
RETURNS   constants imported by the rest of the app; nothing here talks to a service
"""

import os
from urllib.parse import quote, urlsplit


def _env(*names: str, default: str | None = None) -> str | None:
    """First non-empty variable of `names`. Stray quotes from copy-pasting are removed."""
    for name in names:
        value = (os.getenv(name) or "").strip().strip('"').strip("'").strip()
        if value:
            return value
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


PG_DSN, PG_HOST = _dsn_from_host(_env("Host"))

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
# A question is refused without calling the model when retrieval finds nothing relevant: no chunk
# shares a keyword with it AND the best embedding match is weaker than this cosine similarity.
# Measured with voyage-4 (512 dims) on ecommerce_policies.pdf, questions in 7 languages: policy
# questions 0.52-0.64, off-topic questions <= 0.23, questions about the assistant <= 0.33.
MIN_DENSE_SCORE = float(os.getenv("MIN_DENSE_SCORE", "0.35"))
# Measured in English, Thai, Chinese and Myanmar: greetings and questions about the assistant 0.60-0.95,
# real questions <= 0.56 ("can you help me return an item?").
ABOUT_SIMILARITY = float(os.getenv("ABOUT_SIMILARITY", "0.60"))

# Answers
ASSISTANT_NAME = os.getenv("ASSISTANT_NAME", "the Cortex assistant")

# HTTP
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS", "http://localhost:3000,http://localhost:5173"
    ).split(",")
    if o.strip()
]
