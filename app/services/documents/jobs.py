"""
jobs.py: one ingestion job from the backend: read the file it names from S3 and index it as the
chunks of that document.

The backend saves the upload in S3, adds a documents row (status Pending) and sends a job on the
jobs queue; the worker (app/workers/ingestion.py) hands each job to run() and reports the outcome
on the results queue.

RECEIVES  parse(body)   the SQS message body, JSON, as the backend sends it:
            {"type": "document.ingest", "version": 1,
             "documentId": uuid,              required; the documents row the chunks belong to
             "organizationId": uuid,          informational; the documents row decides
             "bucket": "...",                 optional, defaults to S3__BucketName
             "key": "orgs/<org>/documents/<id>.pdf",   required
             "contentType": "...", "sizeBytes": n, "fileName": "...", "queuedAt": ISO 8601}
            Key casing doesn't matter (documentId, DocumentId and document_id all work).
          run(job)      a Job from parse()
RETURNS   run           {"document_id", "organization_id", "title", "chunks"}
RAISES    BadJob        the message can't be used (not JSON, other type, no documentId / key)
          ServiceError  404 no such file or document, 413 too large, 415 file type,
                        422 no text (all permanent); 503 Voyage or Postgres failed (retry)
          other         S3 credentials / network errors (retry)
"""

import json
import re
import uuid
from dataclasses import dataclass
from pathlib import PurePosixPath

from app.core.config import DOCX_CONTENT_TYPE, MAX_UPLOAD_BYTES
from app.core.errors import ServiceError
from app.repositories import files
from app.services.documents import ingestion

JOB_TYPE = "document.ingest"
CONTENT_TYPES = {"application/pdf": ".pdf", DOCX_CONTENT_TYPE: ".docx", "text/plain": ".txt",
                 "text/markdown": ".md", "text/x-markdown": ".md"}


class BadJob(Exception):
    def __init__(self, message: str, document_id: str | None = None, organization_id: str | None = None):
        super().__init__(message)
        self.document_id = document_id            # whatever could be read, so the backend can
        self.organization_id = organization_id    # match the failure to its document


@dataclass
class Job:
    document_id: str
    key: str
    organization_id: str | None = None
    bucket: str | None = None
    file_name: str | None = None
    content_type: str | None = None
    size_bytes: int | None = None


def _norm(key: str) -> str:
    """documentId, DocumentId, document_id -> "documentid", so the JSON casing doesn't matter."""
    return re.sub(r"[^a-z0-9]", "", key.lower())


def _text(value) -> str | None:
    return (str(value).strip() or None) if value is not None else None


def parse(body: str) -> Job:
    try:
        raw = json.loads(body)
    except (TypeError, ValueError):
        raise BadJob("The message body is not JSON.")
    if not isinstance(raw, dict):
        raise BadJob("The message body is not a JSON object.")
    data = {_norm(k): v for k, v in raw.items()}
    pick = lambda *names: next((_text(data[n]) for n in names if _text(data.get(n))), None)

    document_id, organization_id = pick("documentid"), pick("organizationid")
    job_type = pick("type")
    if job_type and job_type != JOB_TYPE:
        raise BadJob(f"Unknown job type {job_type!r}.", document_id, organization_id)
    if not document_id:
        raise BadJob("The job has no documentId.", None, organization_id)
    try:
        document_id = str(uuid.UUID(document_id))
    except ValueError:
        raise BadJob("documentId is not a UUID.", document_id, organization_id)
    key = pick("key", "s3key", "objectkey")
    if not key:
        raise BadJob("The job has no key.", document_id, organization_id)
    size = pick("sizebytes")
    return Job(document_id=document_id, key=key, organization_id=organization_id,
               bucket=pick("bucket", "bucketname"), file_name=pick("filename"),
               content_type=pick("contenttype"), size_bytes=int(size) if size and size.isdigit() else None)


def _file_name(job: Job, content_type: str | None) -> str:
    """A name whose extension picks the loader: fileName, else the key's last part, with an
    extension from the content type when neither has a supported one."""
    name = PurePosixPath(job.file_name or job.key).name or "document"
    if PurePosixPath(name).suffix.lower() not in ingestion.SUPPORTED_SUFFIXES:
        mime = (job.content_type or content_type or "").split(";")[0].strip().lower()
        if mime in CONTENT_TYPES:
            name += CONTENT_TYPES[mime]
    return name


async def run(job: Job) -> dict:
    if job.size_bytes and job.size_bytes > MAX_UPLOAD_BYTES:
        raise ServiceError(413, f"That file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        data, content_type = await files.download(job.key, job.bucket, MAX_UPLOAD_BYTES)
    except files.FileNotFound as e:
        raise ServiceError(404, str(e))
    except files.FileTooLarge:
        raise ServiceError(413, f"That file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    name = _file_name(job, content_type)
    return await ingestion.ingest(
        ingestion.load_file(name, data), job.document_id, title=job.file_name or name,
        extra_metadata={"s3_key": job.key,
                        "content_type": job.content_type or content_type or "application/octet-stream"},
    )
