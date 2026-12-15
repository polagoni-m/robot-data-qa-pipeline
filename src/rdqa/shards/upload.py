"""Upload a packaged variant to S3 (MinIO) under a versioned prefix.

Order matters: shards first, then ``manifest.parquet``, then ``manifest.json`` last. A reader that
finds ``manifest.json`` therefore finds every shard it lists. Bucket versioning is switched on, and
the S3 version id and ETag of every object go into the upload receipt (``_upload_receipt.json`` next
to the manifest, and returned), which is the MinIO side of the lineage record.
"""

from __future__ import annotations

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import manifest as mf
from .blobio import S3Blobs


def upload(local_variant: str | Path, s3_uri: str, workers: int = 8) -> dict:
    t0 = time.perf_counter()
    src = Path(local_variant)
    m = mf.parse((src / mf.MANIFEST_JSON).read_bytes())
    dst = S3Blobs(s3_uri)
    status = dst.ensure_bucket(versioning=True)

    def put(s: dict) -> dict:
        r = dst.put_file(s["path"], src / s["path"], s["sha256"])
        return {"path": s["path"], "bytes": s["bytes"], "sha256": s["sha256"], **r}

    with ThreadPoolExecutor(workers) as ex:
        objs = list(ex.map(put, m["shards"]))
    objs.append({"path": mf.MANIFEST_PARQUET, **dst.put_file(mf.MANIFEST_PARQUET, src / mf.MANIFEST_PARQUET)})
    man = dst.put_file(mf.MANIFEST_JSON, src / mf.MANIFEST_JSON)  # commit point
    receipt = {"location": dst.location, "bucket": dst.bucket, "bucket_versioning": status,
               "dataset": m["dataset"], "dataset_version": m["dataset_version"], "format": m["format"],
               "content_digest": m["content_digest"], "bytes": m["bytes"], "objects": objs,
               "manifest": {"path": mf.MANIFEST_JSON, **man}, "seconds": round(time.perf_counter() - t0, 3)}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(receipt, f, indent=1)
    dst.put_file("_upload_receipt.json", f.name)
    Path(f.name).unlink()
    return receipt
