"""
aws.py: the AWS clients (boto3), created on first use and shared. boto3 clients are thread-safe;
their calls block, so async code runs them with asyncio.to_thread.

RETURNS
  s3()    boto3 S3 client    region S3__Region, keys S3__AccessKeyId / S3__SecretAccessKey
  sqs()   boto3 SQS client   region Sqs__Region, keys Sqs__AccessKeyId / Sqs__SecretAccessKey
  Without keys, boto3 uses its usual chain (AWS_ACCESS_KEY_ID, ~/.aws, an IAM role).
"""

from functools import cache

import boto3
from botocore.config import Config

from app.core import config

# standard retry mode backs off on throttling and 5xx by itself
_RETRIES = Config(retries={"max_attempts": 5, "mode": "standard"})


def _keys(access_key_id: str | None, secret_access_key: str | None) -> dict:
    if access_key_id and secret_access_key:
        return {"aws_access_key_id": access_key_id, "aws_secret_access_key": secret_access_key}
    return {}


@cache
def s3():
    return boto3.client("s3", region_name=config.S3_REGION, config=_RETRIES,
                        **_keys(config.S3_ACCESS_KEY_ID, config.S3_SECRET_ACCESS_KEY))


@cache
def sqs():
    # long polls wait up to 20 s, so the read timeout must be longer than that
    return boto3.client("sqs", region_name=config.SQS_REGION,
                        config=_RETRIES.merge(Config(read_timeout=30)),
                        **_keys(config.SQS_ACCESS_KEY_ID, config.SQS_SECRET_ACCESS_KEY))
