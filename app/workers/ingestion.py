"""
workers/ingestion.py: the ingestion worker. Reads jobs from the SQS jobs queue, indexes the S3 file
each one names (services/documents/jobs.py), then reports on the results queue.

Run:   inside the API: main.py starts it when Sqs__JobsQueueUrl is set (INGESTION_WORKER=auto)
       on its own:     python -m app.workers.ingestion    (then set INGESTION_WORKER=off on the API)

For each job message ({"type": "document.ingest", "documentId", "key", ...}, see jobs.py):
  1. received with a visibility timeout of WORKER_VISIBILITY_SECONDS, renewed while it runs, so a
     big file isn't handed to a second worker halfway through
  2. started  -> "ingestion.started" sent to the results queue (backend sets status = Processing)
  3. done     -> the document's chunks are in public.document_chunks; "ingestion.succeeded" with
                 chunkCount sent (backend sets status = Ready), job deleted
  4. failed for good (bad message, no such file or document, file type, no text, too large)
              -> "ingestion.failed" with error sent (backend sets status = Failed), job deleted
  5. failed for now (Voyage / Postgres / S3 unreachable)
              -> nothing sent; the job comes back after a pause (30 s x attempt) and is retried,
                 up to WORKER_MAX_ATTEMPTS receives, then handled as 4 (before the queue's DLQ
                 limit of 5 receives)
  The job is deleted only after its final result was sent: if sending fails the job runs again
  (indexing the same document replaces its chunks).

Result message on the results queue (JSON, camelCase like the job):
  {"type": "ingestion.started" | "ingestion.succeeded" | "ingestion.failed", "version": 1,
   "documentId", "organizationId", "chunkCount": int | null, "error": str | null,
   "occurredAt": ISO 8601 UTC}
"""

import asyncio
import json
from datetime import datetime, timezone

from app.core import aws, config
from app.core.errors import ServiceError
from app.core.logs import log as _root_log
from app.repositories import queues
from app.services.documents import jobs

log = _root_log.getChild("worker")
WAIT_SECONDS = 10           # long poll; shorter than 20 s so shutdown isn't held up by an open poll
RETRY_PAUSE_SECONDS = 30    # first pause after a temporary failure, times the attempt number
QUEUE_ERROR_PAUSE = 15      # after the queue itself couldn't be read (credentials, network)


def enabled() -> bool:
    mode = config.INGESTION_WORKER
    if mode in ("on", "true", "1") and not config.SQS_JOBS_QUEUE_URL:
        log.error("INGESTION_WORKER=%s but Sqs__JobsQueueUrl is not set: worker not started.", mode)
        return False
    return mode in ("on", "true", "1") or (mode == "auto" and bool(config.SQS_JOBS_QUEUE_URL))


async def run() -> None:
    """Runs WORKER_CONCURRENCY consumers until cancelled."""
    if not config.SQS_JOBS_QUEUE_URL:
        raise RuntimeError("Set Sqs__JobsQueueUrl to run the ingestion worker.")
    if not config.SQS_RESULTS_QUEUE_URL:
        log.warning("Sqs__ResultsQueueUrl is not set: job results will only be logged.")
    try:
        await asyncio.to_thread(queues.ensure_queues)
    except Exception as e:
        log.warning("Could not verify/create SQS queues on startup: %s: %s", type(e).__name__, e)
    log.info("Ingestion worker reading %s (%d at a time, bucket %s, database %s)",
             config.SQS_JOBS_QUEUE_URL.rsplit("/", 1)[-1], config.WORKER_CONCURRENCY,
             config.S3_BUCKET, config.PG_HOST)
    await asyncio.gather(*(_consume() for _ in range(max(1, config.WORKER_CONCURRENCY))))


async def _consume() -> None:
    while True:
        try:
            messages = await asyncio.to_thread(_receive)
        except Exception as e:
            log.error("Couldn't read the jobs queue: %s: %s", type(e).__name__, e)
            await asyncio.sleep(QUEUE_ERROR_PAUSE)
            continue
        for message in messages:
            try:
                await _handle(message)
            except Exception:   # a bug here mustn't stop the worker; the job comes back later
                log.exception("Unexpected error handling message %s", message.get("MessageId"))


# --------------------------------------------------------------------------
# One message
# --------------------------------------------------------------------------

async def _handle(message: dict) -> None:
    receipt = message["ReceiptHandle"]
    message_id = message["MessageId"]
    attempt = int(message.get("Attributes", {}).get("ApproximateReceiveCount", "1"))
    heartbeat = asyncio.create_task(_keep_invisible(receipt))
    document_id, organization_id = None, None
    name = message_id
    try:
        job = jobs.parse(message.get("Body", ""))
        document_id, organization_id, name = job.document_id, job.organization_id, job.document_id
        log.info("Document %s: indexing s3://%s/%s (attempt %d)",
                 name, job.bucket or config.S3_BUCKET, job.key, attempt)
        try:
            await asyncio.to_thread(_report, "ingestion.started", document_id, organization_id,
                                    message_id, attempt)
        except Exception as e:
            log.warning("Document %s: couldn't send ingestion.started: %s: %s", name, type(e).__name__, e)
        ingested = await jobs.run(job)
        organization_id = ingested["organization_id"]
        event_type, chunk_count, error = "ingestion.succeeded", ingested["chunks"], None
    except jobs.BadJob as e:
        document_id, organization_id = e.document_id, e.organization_id
        event_type, chunk_count, error = "ingestion.failed", None, str(e)
    except ServiceError as e:
        if e.status >= 500 and attempt < config.WORKER_MAX_ATTEMPTS:
            return await _retry_later(receipt, attempt, name, e.message, heartbeat)
        event_type, chunk_count, error = "ingestion.failed", None, e.message
    except Exception as e:
        if attempt < config.WORKER_MAX_ATTEMPTS:
            return await _retry_later(receipt, attempt, name, f"{type(e).__name__}: {e}", heartbeat)
        event_type, chunk_count, error = "ingestion.failed", None, f"{type(e).__name__}: {e}"
    finally:
        heartbeat.cancel()

    if event_type == "ingestion.succeeded":
        log.info("Document %s: done, %d chunks", name, chunk_count)
    else:
        log.warning("Document %s: failed: %s", name, error)
    try:
        if document_id:
            await asyncio.to_thread(_report, event_type, document_id, organization_id,
                                    message_id, attempt, chunk_count=chunk_count, error=error)
        await asyncio.to_thread(aws.sqs().delete_message,
                                QueueUrl=config.SQS_JOBS_QUEUE_URL, ReceiptHandle=receipt)
    except Exception as e:   # job stays on the queue and runs again
        log.error("Document %s: couldn't send its result or delete the job: %s: %s",
                  name, type(e).__name__, e)


async def _retry_later(receipt: str, attempt: int, name: str, error: str, heartbeat: asyncio.Task) -> None:
    heartbeat.cancel()
    pause = min(RETRY_PAUSE_SECONDS * attempt, 900)
    log.warning("Document %s: attempt %d of %d failed, retrying in %d s: %s",
                name, attempt, config.WORKER_MAX_ATTEMPTS, pause, error)
    try:
        await asyncio.to_thread(aws.sqs().change_message_visibility, QueueUrl=config.SQS_JOBS_QUEUE_URL,
                                ReceiptHandle=receipt, VisibilityTimeout=pause)
    except Exception as e:   # it comes back anyway when the current timeout ends
        log.warning("Document %s: couldn't schedule the retry: %s", name, e)


async def _keep_invisible(receipt: str) -> None:
    """Renews the visibility timeout while the job runs."""
    every = max(5, config.WORKER_VISIBILITY_SECONDS // 2)
    while True:
        await asyncio.sleep(every)
        try:
            await asyncio.to_thread(aws.sqs().change_message_visibility,
                                    QueueUrl=config.SQS_JOBS_QUEUE_URL, ReceiptHandle=receipt,
                                    VisibilityTimeout=config.WORKER_VISIBILITY_SECONDS)
        except Exception as e:
            log.warning("Couldn't extend a job's visibility timeout: %s", e)


# --------------------------------------------------------------------------
# SQS calls (blocking; run in a thread)
# --------------------------------------------------------------------------

def _receive() -> list[dict]:
    return aws.sqs().receive_message(
        QueueUrl=config.SQS_JOBS_QUEUE_URL,
        MaxNumberOfMessages=1,
        WaitTimeSeconds=WAIT_SECONDS,
        VisibilityTimeout=config.WORKER_VISIBILITY_SECONDS,
        MessageSystemAttributeNames=["ApproximateReceiveCount"],
    ).get("Messages", [])


def _report(event_type: str, document_id: str, organization_id: str | None,
            message_id: str, attempt: int, chunk_count: int | None = None,
            error: str | None = None) -> None:
    if not config.SQS_RESULTS_QUEUE_URL:
        return
    payload = {
        "type": event_type,
        "version": 1,
        "documentId": document_id,
        "organizationId": organization_id,
        "chunkCount": chunk_count,
        "error": error,
        "occurredAt": datetime.now(timezone.utc).isoformat(),
    }
    extra = {}
    if config.SQS_RESULTS_QUEUE_URL.endswith(".fifo"):
        extra = {"MessageGroupId": document_id or "ingestion",
                 "MessageDeduplicationId": f"{message_id}-{attempt}-{event_type}"}
    aws.sqs().send_message(QueueUrl=config.SQS_RESULTS_QUEUE_URL,
                           MessageBody=json.dumps(payload), **extra)


async def _main() -> None:
    from app.repositories import database
    try:
        await run()
    finally:
        await database.close()


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        pass
