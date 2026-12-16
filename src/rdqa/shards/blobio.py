"""Blob access for shard files: a local directory or an S3 prefix (MinIO), behind one small interface.

S3 endpoint and credentials come from the same environment variables as the rest of the pipeline
(``RDQA_S3_ENDPOINT``, ``RDQA_S3_ACCESS_KEY``, ``RDQA_S3_SECRET_KEY``; see ``rdqa.config``).
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
from pathlib import Path
from typing import BinaryIO

from ..config import get_settings

CHUNK = 1 << 20


def sha256_stream(f: BinaryIO) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    while True:
        b = f.read(CHUNK)
        if not b:
            return h.hexdigest(), n
        h.update(b)
        n += len(b)


def sha256_file(path: str | Path) -> str:
    with open(path, "rb") as f:
        return sha256_stream(f)[0]


class LocalBlobs:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.location = str(self.root)

    def path(self, rel: str) -> Path:
        return self.root / rel

    def exists(self, rel: str) -> bool:
        return self.path(rel).is_file()

    def size(self, rel: str) -> int:
        return self.path(rel).stat().st_size

    def open(self, rel: str) -> BinaryIO:
        return open(self.path(rel), "rb")

    def read(self, rel: str) -> bytes:
        return self.path(rel).read_bytes()

    def list(self, prefix: str = "") -> list[str]:
        if not self.root.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*")
                      if p.is_file() and str(p.relative_to(self.root)).startswith(prefix))

    def put_file(self, rel: str, src: str | Path, sha256: str | None = None) -> dict:
        dst = self.path(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return {"key": rel, "version_id": None, "etag": None}


def s3_client():
    import boto3
    from botocore.config import Config

    s = get_settings()
    return boto3.client("s3", endpoint_url=s.s3_endpoint, aws_access_key_id=s.s3_access_key,
                        aws_secret_access_key=s.s3_secret_key, region_name="us-east-1",
                        config=Config(signature_version="s3v4", retries={"max_attempts": 3},
                                      max_pool_connections=32))


def split_s3(uri: str) -> tuple[str, str]:
    assert uri.startswith("s3://"), uri
    bucket, _, prefix = uri[5:].partition("/")
    return bucket, prefix.strip("/")


class S3Blobs:
    """Objects under ``s3://bucket/prefix``. The boto3 client is created lazily so the object can be
    pickled into DataLoader worker processes (each worker then builds its own client)."""

    def __init__(self, uri: str):
        self.bucket, self.prefix = split_s3(uri)
        self.location = uri.rstrip("/")
        self._c, self._pid = None, None

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_c"] = None
        return d

    @property
    def c(self):
        # one client per process: DataLoader workers are forked, and a client inherited from the parent
        # would share its pooled HTTP connections with it (interleaved responses, corrupt reads)
        if self._c is None or self._pid != os.getpid():
            self._c, self._pid = s3_client(), os.getpid()
        return self._c

    def key(self, rel: str) -> str:
        return f"{self.prefix}/{rel}" if self.prefix else rel

    def exists(self, rel: str) -> bool:
        try:
            self.c.head_object(Bucket=self.bucket, Key=self.key(rel))
            return True
        except Exception:
            return False

    def size(self, rel: str) -> int:
        return int(self.c.head_object(Bucket=self.bucket, Key=self.key(rel))["ContentLength"])

    def open(self, rel: str) -> BinaryIO:
        return self.c.get_object(Bucket=self.bucket, Key=self.key(rel))["Body"]

    def read(self, rel: str) -> bytes:
        return self.open(rel).read()

    def list(self, prefix: str = "") -> list[str]:
        out, token = [], None
        base = self.key(prefix) if prefix else (self.prefix + "/" if self.prefix else "")
        while True:
            kw = {"Bucket": self.bucket, "Prefix": base}
            if token:
                kw["ContinuationToken"] = token
            r = self.c.list_objects_v2(**kw)
            for o in r.get("Contents", []):
                k = o["Key"]
                out.append(k[len(self.prefix) + 1:] if self.prefix else k)
            if not r.get("IsTruncated"):
                return sorted(out)
            token = r["NextContinuationToken"]

    def ensure_bucket(self, versioning: bool = True) -> str:
        names = {b["Name"] for b in self.c.list_buckets().get("Buckets", [])}
        if self.bucket not in names:
            self.c.create_bucket(Bucket=self.bucket)
        if versioning:
            self.c.put_bucket_versioning(Bucket=self.bucket, VersioningConfiguration={"Status": "Enabled"})
        return self.c.get_bucket_versioning(Bucket=self.bucket).get("Status", "Disabled")

    def put_file(self, rel: str, src: str | Path, sha256: str | None = None) -> dict:
        extra = {"Metadata": {"sha256": sha256}} if sha256 else {}
        with open(src, "rb") as f:
            r = self.c.put_object(Bucket=self.bucket, Key=self.key(rel), Body=f, **extra)
        return {"key": self.key(rel), "version_id": r.get("VersionId"), "etag": r.get("ETag", "").strip('"')}

    def delete_prefix(self) -> int:
        """Delete every object version under the prefix (cleanup of generated data). The prefix is matched
        as a directory, so ``.../v001`` does not also delete ``.../v0010/...``."""
        n, kw = 0, {"Bucket": self.bucket, "Prefix": self.prefix + "/" if self.prefix else ""}
        while True:
            r = self.c.list_object_versions(**kw)
            objs = [{"Key": v["Key"], "VersionId": v["VersionId"]}
                    for v in r.get("Versions", []) + r.get("DeleteMarkers", [])]
            for i in range(0, len(objs), 1000):
                self.c.delete_objects(Bucket=self.bucket, Delete={"Objects": objs[i:i + 1000], "Quiet": True})
            n += len(objs)
            if not r.get("IsTruncated"):
                return n
            kw.update(KeyMarker=r["NextKeyMarker"], VersionIdMarker=r["NextVersionIdMarker"])


def blobs_for(location: str | Path):
    loc = str(location)
    return S3Blobs(loc) if loc.startswith("s3://") else LocalBlobs(loc)


class S3RangeFile(io.RawIOBase):
    """Seekable read-only view of one S3 object; every read is a ranged GET. Used for Parquet on S3
    (footer + column chunks of the row groups actually read). Plain boto3, so it is safe to use in
    forked DataLoader workers (unlike initialising the AWS C++ SDK before fork)."""

    def __init__(self, blobs: S3Blobs, rel: str):
        self.blobs, self.key = blobs, blobs.key(rel)
        self.size = blobs.size(rel)
        self.pos = 0
        self.requests = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = self.blobs.c.get_object(Bucket=self.blobs.bucket, Key=self.key,
                                       Range=f"bytes={self.pos}-{end}")["Body"].read()
        self.requests += 1
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_s3_seekable(blobs: S3Blobs, rel: str, buffer: int = 1 << 20):
    return io.BufferedReader(S3RangeFile(blobs, rel), buffer_size=buffer)


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
