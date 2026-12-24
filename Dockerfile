FROM python:3.12-slim-bookworm

# Build-time toggles:
# - TF_PACKAGE: supports both linux/arm64 (Apple Silicon) and linux/x86_64
# - INSTALL_BROWSER: set to "true" (default) for universal JS SPA crawling via Crawl4AI/Playwright;
#   set to "false" for a slim HTTP+API-only image.
ARG TF_PACKAGE="tensorflow>=2.18.0,<2.20.0"
ARG INSTALL_BROWSER="true"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    INTENT_MODEL_DEVICE=cpu \
    CUDA_VISIBLE_DEVICES=-1 \
    CRAWL4_AI_BASE_DIRECTORY=/tmp/cortex-crawl4ai \
    CRAWL4AI_TELEMETRY=false \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

WORKDIR /app

# Install curl + explicit Debian Bookworm Chromium & Playwright Node-driver libraries
# (`libatomic1` is required by Playwright's bundled Node.js driver on linux/arm64;
# installing Bookworm libs explicitly avoids flaky `playwright install --with-deps` issues).
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    unzip \
    xz-utils \
    libatomic1 \
    libfontconfig1 \
    libfreetype6 \
    libnss3 \
    libnspr4 \
    libatk1.0-0 \
    libatk-bridge2.0-0 \
    libcups2 \
    libdrm2 \
    libdbus-1-3 \
    libxkbcommon0 \
    libatspi2.0-0 \
    libxcomposite1 \
    libxdamage1 \
    libxfixes3 \
    libxrandr2 \
    libgbm1 \
    libasound2 \
    libpango-1.0-0 \
    libcairo2 \
    libxshmfence1 \
    libglib2.0-0 \
    libx11-6 \
    libx11-xcb1 \
    libxcb1 \
    libxext6 \
    fonts-liberation \
    fonts-noto-color-emoji \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./

RUN pip install --upgrade pip \
    && pip install -r requirements.txt "${TF_PACKAGE}"

RUN if [ "${INSTALL_BROWSER}" = "true" ]; then \
      python -m playwright --version \
      && python -m playwright install chromium; \
    fi

COPY app ./app
COPY infrastructure ./infrastructure
COPY intent_classification ./intent_classification
COPY web_crawl ./web_crawl
COPY website_ingestion ./website_ingestion
COPY Intent_classifier/intent_classifier.keras \
     Intent_classifier/intent_labels.json \
     Intent_classifier/training_data.csv \
     ./Intent_classifier/

RUN mkdir -p "${CRAWL4_AI_BASE_DIRECTORY}"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health/live || exit 1

# Single worker by default so TensorFlow model weights are not duplicated in memory.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
