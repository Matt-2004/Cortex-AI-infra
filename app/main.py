"""
main.py: builds the FastAPI app: CORS, routers, error handling, shutdown.

Run:   uvicorn app.main:app --reload --port 8000
Needs: CORTEX_AI_DATABASE_URL (Render Postgres + pgvector), GROQ_API_KEY (answers), VOYAGE_API_KEY (embeddings)
       Sqs__* / S3__* for ingestion jobs from the backend (workers/ingestion.py, started here)

Folders, in the order a request goes through them (each file's header says what it receives and returns):
  routers/       HTTP only: parse the request, call a service, shape the response
  schemas/       request bodies the routers accept
  services/      the logic; raise ServiceError, never HTTP types
    documents/     add, list and delete documents
    retrieval/     find the passages that match a question
    chat/          write the answer
  repositories/  storage only: every Postgres read/write and S3 download, no rules
  workers/       background loops: the SQS ingestion worker
  core/          shared by all: settings, model and AWS clients, ServiceError, logger
"""

import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import CORS_ORIGINS, LOCAL_STORAGE_ENABLED
from app.core.errors import ServiceError
from app.repositories import database
from app.routers import chat, documents
from app.workers import ingestion as ingestion_worker


@asynccontextmanager
async def lifespan(app: FastAPI):
    # SQS ingestion jobs from the backend, processed in the background next to the API
    worker = asyncio.create_task(ingestion_worker.run()) if ingestion_worker.enabled() else None
    yield
    if worker:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker
    await database.close()


app = FastAPI(title="Cortex policy assistant", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Accept"],
)


@app.exception_handler(ServiceError)
async def service_error(request: Request, exc: ServiceError):
    return JSONResponse(status_code=exc.status, content={"detail": exc.message})


app.include_router(chat.router)
if LOCAL_STORAGE_ENABLED:
    # Local development only: stores raw uploaded files in local pgvector instead of S3/.NET backend
    from app.routers import local_documents

    app.include_router(local_documents.router)
app.include_router(documents.router)


@app.get("/health")
async def health():
    return {"status": "ok"}
