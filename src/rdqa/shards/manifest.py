"""Dataset-version manifests: one per packaged (dataset, version, format) variant.

The manifest is the only thing a reader or verifier trusts. It is written after every shard is
closed and renamed into place, and on S3 it is uploaded after all shards, so a version without a
manifest is incomplete by definition. It holds no timestamps: packing the same inputs with the same
settings gives the same manifest bytes, and ``content_digest`` (SHA-256 over the sorted
``path sha256 num_samples`` lines) is a stable id for the content.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .blobio import atomic_write_bytes

MANIFEST_VERSION = 1
MANIFEST_JSON = "manifest.json"
MANIFEST_PARQUET = "manifest.parquet"


class ManifestError(Exception):
    pass


def keys_digest(keys: list[str]) -> str:
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def content_digest(shards: list[dict]) -> str:
    lines = sorted(f"{s['path']} {s['sha256']} {s['num_samples']}" for s in shards)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def build(dataset: str, version: str, schema_version: int, fmt: str, fields: list[str], shards: list[dict],
          lineage: dict | None = None, config: dict | None = None) -> dict:
    shards = sorted(shards, key=lambda s: s["path"])
    splits: dict[str, dict] = {}
    for s in shards:
        sp = splits.setdefault(s["split"], {"num_samples": 0, "num_shards": 0, "bytes": 0, "groups": set()})
        sp["num_samples"] += s["num_samples"]
        sp["num_shards"] += 1
        sp["bytes"] += s["bytes"]
        sp["groups"].update(s["groups"])
    for sp in splits.values():
        sp["num_groups"] = len(sp["groups"])
        sp["groups"] = sorted(sp["groups"])
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset": dataset,
        "dataset_version": version,
        "schema_version": int(schema_version),
        "format": fmt,
        "fields": list(fields),
        "num_samples": sum(s["num_samples"] for s in shards),
        "num_shards": len(shards),
        "bytes": sum(s["bytes"] for s in shards),
        "content_digest": content_digest(shards),
        "splits": dict(sorted(splits.items())),
        "shards": shards,
        "config": config or {},
        "lineage": lineage or {},
    }


def to_bytes(m: dict) -> bytes:
    return (json.dumps(m, indent=1, sort_keys=True) + "\n").encode()


def write(dir_: str | Path, m: dict) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = Path(dir_)
    cols = ["path", "split", "sha256", "bytes", "num_samples", "first_key", "last_key", "keys_sha256"]
    rows = [{c: s.get(c) for c in cols} | {"groups": s["groups"], "row_groups": s.get("row_groups")}
            for s in m["shards"]]
    t = pa.Table.from_pylist(rows, schema=pa.schema(
        [("path", pa.string()), ("split", pa.string()), ("sha256", pa.string()), ("bytes", pa.int64()),
         ("num_samples", pa.int64()), ("first_key", pa.string()), ("last_key", pa.string()),
         ("keys_sha256", pa.string()), ("groups", pa.list_(pa.string())), ("row_groups", pa.int64())],
        metadata={"rdqa.dataset": m["dataset"], "rdqa.dataset_version": m["dataset_version"],
                  "rdqa.schema_version": str(m["schema_version"]), "rdqa.content_digest": m["content_digest"]}))
    tmp = d / (MANIFEST_PARQUET + ".tmp")
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, tmp)
    tmp.replace(d / MANIFEST_PARQUET)
    atomic_write_bytes(d / MANIFEST_JSON, to_bytes(m))  # last: its presence marks the version complete
    return d / MANIFEST_JSON


REQUIRED = ("dataset", "dataset_version", "schema_version", "format", "fields", "shards", "content_digest")
SHARD_REQUIRED = ("path", "split", "sha256", "bytes", "num_samples", "keys_sha256", "groups")


def parse(data: bytes) -> dict:
    try:
        m = json.loads(data)
    except Exception as e:
        raise ManifestError(f"manifest is not valid JSON: {e}") from e
    missing = [k for k in REQUIRED if k not in m]
    if missing:
        raise ManifestError(f"manifest misses {missing}")
    for s in m["shards"]:
        miss = [k for k in SHARD_REQUIRED if k not in s]
        if miss:
            raise ManifestError(f"shard entry {s.get('path')} misses {miss}")
    if content_digest(m["shards"]) != m["content_digest"]:
        raise ManifestError("content_digest does not match the shard list (manifest edited or damaged)")
    # totals and per-split summaries are derived from the shard list; content_digest does not cover
    # them, so check them here (an edited total would otherwise pass)
    ref = build(m["dataset"], m["dataset_version"], m["schema_version"], m["format"], m["fields"], m["shards"])
    bad = [k for k in ("num_samples", "num_shards", "bytes", "splits") if k in m and m[k] != ref[k]]
    if bad:
        raise ManifestError(f"manifest {bad} do not match its shard list (manifest edited or damaged)")
    return m


def load(blobs) -> dict:
    """Load and validate ``manifest.json`` from a LocalBlobs/S3Blobs location."""
    try:
        data = blobs.read(MANIFEST_JSON)
    except Exception as e:
        raise ManifestError(f"cannot read {MANIFEST_JSON} at {blobs.location}: {e}") from e
    return parse(data)
