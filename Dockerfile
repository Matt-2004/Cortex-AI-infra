FROM python:3.12-slim-bookworm

# Plain docker build produces the slim EC2 image. Opt in to optional heavy features:
#   --build-arg INSTALL_BROWSER=true   (JavaScript SPA rendering via Crawl4AI/Playwright)
#   --build-arg INSTALL_RERANKER=true  (PyTorch neural cross-encoder reranker)
ARG INSTALL_BROWSER=false
ARG INSTALL_RERANKER=false
ARG TF_PACKAGE

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    INTENT_MODEL_DEVICE=cpu \
    CUDA_VISIBLE_DEVICES=-1 \
    CRAWL4_AI_BASE_DIRECTORY=/tmp/cortex-crawl4ai \
    CRAWL4AI_TELEMETRY=false \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

WORKDIR /app

COPY requirements.txt ./

# Keep version constraints in requirements.txt. Omitting Crawl4AI selects
# the application's HTTP crawler and avoids its browser/driver dependencies.
RUN set -eu; \
    case "${INSTALL_BROWSER}" in \
      true) cp requirements.txt /tmp/runtime-requirements.txt ;; \
      false) sed '/^crawl4ai[<=>]/d' requirements.txt > /tmp/runtime-requirements.txt ;; \
      *) echo "INSTALL_BROWSER must be true or false" >&2; exit 1 ;; \
    esac; \
    if [ -z "${TF_PACKAGE:-}" ]; then \
      case "$(uname -m)" in \
        x86_64) TF_PACKAGE='tensorflow-cpu>=2.18.0,<2.20.0' ;; \
        *) TF_PACKAGE='tensorflow>=2.18.0,<2.20.0' ;; \
      esac; \
    fi; \
    pip install -r /tmp/runtime-requirements.txt "${TF_PACKAGE}"; \
    rm /tmp/runtime-requirements.txt

RUN if [ "${INSTALL_BROWSER}" = true ]; then \
      apt-get update && apt-get install -y --no-install-recommends libatomic1 \
      && python -m playwright install --with-deps chromium \
      && rm -rf /var/lib/apt/lists/*; \
    fi

# Optional: PyTorch CPU + sentence-transformers for neural cross-encoder reranking.
# Disabled by default on EC2 to save ~800 MB image size and ~2 GB runtime RAM.
ENV USE_TF=0
RUN if [ "${INSTALL_RERANKER}" = "true" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.10.0" \
      && pip install "sentence-transformers>=5.1,<6" "transformers>=4.57,<5" sentencepiece \
      && pip check \
      && python -c "import torch; from sentence_transformers import CrossEncoder; assert torch.version.cuda is None"; \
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
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health/live', timeout=4).close()"]

# Single worker by default so TensorFlow model weights are not duplicated in memory.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
