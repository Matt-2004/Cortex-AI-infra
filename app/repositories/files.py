"""
files.py: reading uploaded files from S3. No business rules here.

RECEIVES  download(key, bucket=None, max_bytes)   bucket defaults to S3__BucketName
RETURNS   (bytes, content_type or None)
RAISES    FileTooLarge     the object is bigger than max_bytes (nothing is downloaded)
          FileNotFound     no such bucket or key
          botocore errors  anything else (credentials, network, throttling)
"""

import asyncio

from botocore.exceptions import ClientError

from app.core import aws, config


class FileNotFound(Exception):
    pass


class FileTooLarge(Exception):
    pass


def _download(key: str, bucket: str, max_bytes: int) -> tuple[bytes, str | None]:
    try:
        obj = aws.s3().get_object(Bucket=bucket, Key=key)
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("NoSuchKey", "NoSuchBucket", "404"):
            raise FileNotFound(f"s3://{bucket}/{key} does not exist.") from e
        raise
    with obj["Body"] as body:
        if obj.get("ContentLength", 0) > max_bytes:
            raise FileTooLarge(f"s3://{bucket}/{key} is larger than {max_bytes // (1024 * 1024)} MB.")
        return body.read(max_bytes + 1), obj.get("ContentType")


async def download(key: str, bucket: str | None = None,
                   max_bytes: int = config.MAX_UPLOAD_BYTES) -> tuple[bytes, str | None]:
    bucket = bucket or config.S3_BUCKET
    if not bucket:
        raise RuntimeError("No S3 bucket: set S3__BucketName.")
    return await asyncio.to_thread(_download, key, bucket, max_bytes)
