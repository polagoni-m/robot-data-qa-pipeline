"""Integrity verifier for a packaged dataset variant (local directory or ``s3://bucket/prefix``).

Checks every shard listed in ``manifest.json``: present, byte size, SHA-256 (recomputed), readable
to the end with the listed sample count and key digest, no duplicate sample keys within or across
shards, and no group (drive / episode) in more than one split. Files under the prefix that the
manifest does not list are reported as warnings.

Exit codes: 0 clean; 2 usage error; 3 manifest missing or invalid; otherwise a bitmask of
  4 missing shard, 8 size mismatch (e.g. truncated), 16 checksum mismatch, 32 duplicate key,
  64 unreadable shard or sample count / key digest mismatch, 128 split leakage.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from dataclasses import asdict, dataclass

from . import manifest as mf
from .blobio import blobs_for
from .formats import parquet_keys, tar_keys

OK, USAGE, MANIFEST = 0, 2, 3
MISSING, SIZE, CHECKSUM, DUPLICATE, PARSE, LEAKAGE = 4, 8, 16, 32, 64, 128
NAMES = {MISSING: "missing", SIZE: "size_mismatch", CHECKSUM: "checksum_mismatch", DUPLICATE: "duplicate_key",
         PARSE: "unreadable_or_count_mismatch", LEAKAGE: "split_leakage", MANIFEST: "manifest_invalid"}


@dataclass
class Finding:
    code: int
    kind: str
    shard: str | None
    detail: str


class _HashingReader:
    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def read(self, n: int = -1) -> bytes:
        b = self.f.read(n) if n is not None and n >= 0 else self.f.read()
        self.h.update(b)
        self.n += len(b)
        return b

    def drain(self) -> None:
        while self.read(1 << 20):
            pass


def group_of(key: str) -> str:
    parts = key.split("/")
    return parts[1] if len(parts) >= 3 else parts[0]


def verify(location: str, deep: bool = True) -> dict:
    t0 = time.perf_counter()
    blobs = blobs_for(location)
    findings: list[Finding] = []

    def add(code: int, shard: str | None, detail: str) -> None:
        findings.append(Finding(code, NAMES[code], shard, detail))

    try:
        m = mf.load(blobs)
    except mf.ManifestError as e:
        add(MANIFEST, None, str(e))
        return _report(location, None, findings, 0, 0, t0, exit_code=MANIFEST)

    seen_keys: dict[str, str] = {}
    group_splits: dict[str, set[str]] = {}
    for s in m["shards"]:
        for g in s["groups"]:
            group_splits.setdefault(g, set()).add(s["split"])
    bytes_read = checked = 0
    listed = {s["path"] for s in m["shards"]}
    for s in m["shards"]:
        p = s["path"]
        if not blobs.exists(p):
            add(MISSING, p, "listed in the manifest but not found")
            continue
        size = blobs.size(p)
        if size != s["bytes"]:
            add(SIZE, p, f"{size} bytes, manifest says {s['bytes']}" + (" (truncated)" if size < s["bytes"] else ""))
        if not deep:
            continue
        keys: list[str] | None = None
        f = blobs.open(p)
        try:
            if m["format"] == "wds":
                hr = _HashingReader(f)
                try:
                    keys = tar_keys(hr)
                except Exception as e:
                    add(PARSE, p, f"tar not readable: {type(e).__name__}: {e}"[:300])
                hr.drain()
                digest, nread = hr.h.hexdigest(), hr.n
            else:
                data = f.read()
                digest, nread = hashlib.sha256(data).hexdigest(), len(data)
                try:
                    keys = parquet_keys(io.BytesIO(data))
                except Exception as e:
                    add(PARSE, p, f"parquet not readable: {type(e).__name__}: {e}"[:300])
        finally:
            f.close()
        bytes_read += nread
        checked += 1
        if digest != s["sha256"]:
            add(CHECKSUM, p, f"sha256 {digest[:16]}..., manifest {s['sha256'][:16]}...")
        if keys is None:
            continue
        if len(keys) != s["num_samples"] or mf.keys_digest(keys) != s["keys_sha256"]:
            add(PARSE, p, f"{len(keys)} samples read, manifest says {s['num_samples']}"
                + ("" if len(keys) != s["num_samples"] else " (key digest differs)"))
        for k in keys:
            if k in seen_keys:
                add(DUPLICATE, p, f"key {k} already in {seen_keys[k]}")
            else:
                seen_keys[k] = p
            group_splits.setdefault(group_of(k), set()).add(s["split"])
    for g, sp in sorted(group_splits.items()):
        if len(sp) > 1:
            add(LEAKAGE, None, f"group {g} appears in splits {sorted(sp)}")
    extra = [k for k in blobs.list() if k not in listed and k not in (mf.MANIFEST_JSON, mf.MANIFEST_PARQUET)
             and not k.startswith("_")]
    code = 0
    for fd in findings:
        code |= fd.code
    return _report(location, m, findings, bytes_read, checked, t0, exit_code=code, extra=extra)


def _report(location, m, findings, bytes_read, checked, t0, exit_code, extra=()):
    return {
        "location": location,
        "dataset": m and m["dataset"], "dataset_version": m and m["dataset_version"],
        "format": m and m["format"], "schema_version": m and m["schema_version"],
        "shards_listed": m and len(m["shards"]), "shards_read": checked,
        "samples_listed": m and m["num_samples"], "bytes_read": bytes_read,
        "seconds": round(time.perf_counter() - t0, 3),
        "exit_code": exit_code, "ok": exit_code == 0,
        "failed_checks": sorted({f.kind for f in findings}),
        "findings": [asdict(f) for f in findings],
        "warnings": [f"unlisted file {k}" for k in extra],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rdqa.shards.verify", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("location", help="variant directory or s3://bucket/prefix holding manifest.json")
    ap.add_argument("--quick", action="store_true", help="presence and size only (no download / checksum)")
    ap.add_argument("--json", help="write the full report here")
    a = ap.parse_args(argv)
    r = verify(a.location, deep=not a.quick)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=1)
    print(f"{r['location']}: {'OK' if r['ok'] else 'FAILED'} exit={r['exit_code']} "
          f"shards={r['shards_read']}/{r['shards_listed']} bytes={r['bytes_read']} {r['seconds']}s")
    for f in r["findings"][:50]:
        print(f"  [{f['kind']}] {f['shard'] or ''} {f['detail']}")
    for w in r["warnings"][:20]:
        print(f"  warning: {w}")
    return r["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
