"""
queues.py: ensures the SQS ingestion queues (and their dead-letter queues) exist.

If a queue at the configured URL already exists, nothing is changed. If it does not exist yet
(e.g. a new AWS account or environment), its DLQ and main queue are created with matching
attributes (long polling, SSE, 4-day retention, and a redrive policy of 5 receives).

Run on its own:  python -m app.repositories.queues
Also called by workers/ingestion.py when the worker starts.
"""

import json

from botocore.exceptions import ClientError

from app.core import aws, config
from app.core.logs import log as _root_log

log = _root_log.getChild("sqs")
MAX_RECEIVE_COUNT = "5"
COMMON_ATTRIBUTES = {
    "MessageRetentionPeriod": "345600",   # 4 days
    "ReceiveMessageWaitTimeSeconds": "20",
    "SqsManagedSseEnabled": "true",
}


def _queue_name(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1]


def _dlq_name(name: str) -> str:
    return f"{name[:-5]}-dlq.fifo" if name.endswith(".fifo") else f"{name}-dlq"


def ensure_queue(queue_url: str, visibility_timeout: int) -> str:
    """Checks `queue_url`; creates the queue and its DLQ if it does not exist. Returns the URL."""
    client = aws.sqs()
    try:
        client.get_queue_attributes(QueueUrl=queue_url, AttributeNames=["QueueArn"])
        return queue_url
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") != "AWS.SimpleQueueService.NonExistentQueue":
            raise

    name = _queue_name(queue_url)
    fifo = {"FifoQueue": "true"} if name.endswith(".fifo") else {}

    dlq_name = _dlq_name(name)
    dlq_url = client.create_queue(QueueName=dlq_name, Attributes={**COMMON_ATTRIBUTES, **fifo})["QueueUrl"]
    dlq_arn = client.get_queue_attributes(QueueUrl=dlq_url, AttributeNames=["QueueArn"])["Attributes"]["QueueArn"]

    redrive = json.dumps({"deadLetterTargetArn": dlq_arn, "maxReceiveCount": MAX_RECEIVE_COUNT})
    created_url = client.create_queue(
        QueueName=name,
        Attributes={
            **COMMON_ATTRIBUTES,
            **fifo,
            "VisibilityTimeout": str(visibility_timeout),
            "RedrivePolicy": redrive,
        },
    )["QueueUrl"]
    log.info("Created SQS queue %s (with DLQ %s)", name, dlq_name)
    return created_url


def ensure_queues() -> list[str]:
    """Ensures the configured jobs and results queues exist."""
    urls = []
    if config.SQS_JOBS_QUEUE_URL:
        urls.append(ensure_queue(config.SQS_JOBS_QUEUE_URL, visibility_timeout=900))
    if config.SQS_RESULTS_QUEUE_URL:
        urls.append(ensure_queue(config.SQS_RESULTS_QUEUE_URL, visibility_timeout=60))
    return urls


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    # reload config if .env provided the queue URLs
    import importlib
    importlib.reload(config)
    for url in ensure_queues():
        print(f"OK {url}")
