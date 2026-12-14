"""Object storage: S3 API (MinIO in the stack) or a local directory with the same interface."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .config import Settings


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LocalStore:
    def __init__(self, root: Path, bucket: str):
        self.root = Path(root) / bucket
        self.bucket = bucket
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return f"file://{p}"

    def get(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def exists(self, key: str) -> bool:
        return (self.root / key).exists()

    def list(self, prefix: str = "") -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()
                      and str(p.relative_to(self.root)).startswith(prefix))

    def uri(self, key: str) -> str:
        return f"file://{self.root / key}"


class S3Store:
    def __init__(self, endpoint: str, access_key: str, secret_key: str, bucket: str):
        import boto3
        from botocore.config import Config

        self.s3 = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name="us-east-1",
            config=Config(signature_version="s3v4", retries={"max_attempts": 3}),
        )
        self.bucket = bucket
        self.ensure_bucket(bucket)

    def ensure_bucket(self, bucket: str) -> None:
        names = {b["Name"] for b in self.s3.list_buckets().get("Buckets", [])}
        if bucket not in names:
            self.s3.create_bucket(Bucket=bucket)

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        return self.uri(key)

    def get(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def exists(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:
            return False

    def list(self, prefix: str = "") -> list[str]:
        keys, token = [], None
        while True:
            kw = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kw["ContinuationToken"] = token
            r = self.s3.list_objects_v2(**kw)
            keys += [o["Key"] for o in r.get("Contents", [])]
            if not r.get("IsTruncated"):
                return keys
            token = r["NextContinuationToken"]

    def uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{key}"


def get_store(settings: Settings, bucket: str | None = None):
    bucket = bucket or settings.bucket
    if settings.storage_backend == "local":
        return LocalStore(settings.local_store, bucket)
    return S3Store(settings.s3_endpoint, settings.s3_access_key, settings.s3_secret_key, bucket)
