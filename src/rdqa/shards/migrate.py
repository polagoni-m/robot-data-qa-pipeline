"""Schema migration + backfill: rewrite a v1 dataset variant as v2, shard by shard.

- Incremental: each output shard is keyed by the SHA-256 of its source shard in a checkpoint file
  (``_migration_checkpoint.json`` in the output directory). Shards whose source is unchanged and
  whose output is present with the recorded size are reused; changed or new source shards are
  migrated; outputs of shards no longer in the source manifest are removed.
- Resumable: the checkpoint is rewritten atomically (temp file + rename) after every finished shard,
  and each output shard is written to a ``.tmp`` file and renamed only when complete. A crash leaves
  at most one partial ``.tmp`` file, which the next run overwrites.
- Idempotent: the output manifest has no timestamps, so a rerun over a finished migration rewrites
  nothing and produces the same manifest bytes.
- Backfill: v2's ``qc_score`` is computed from each sample's primary camera image while rewriting.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import manifest as mf
from .blobio import atomic_write_bytes, blobs_for
from .formats import ParquetShardWriter, TarShardWriter, iter_parquet, iter_tar
from .schema import RENAMES, to_version

CHECKPOINT = "_migration_checkpoint.json"
CHANGES_1_TO_2 = ["rename labels.json -> annotations.json (Parquet column labels -> annotations)",
                  "add meta.qc_score (float in [0, 1], backfilled from the primary camera image)",
                  "Parquet: add top-level qc_score column"]


class SimulatedCrash(RuntimeError):
    pass


def target_fields(fields: list[str], src_version: int, target: int) -> list[str]:
    for v in range(src_version, target):
        fields = [RENAMES[v].get(f, f) for f in fields]
    return fields


def _iter_source(src: str, fmt: str, rel: str):
    b = blobs_for(src)
    if fmt == "wds":
        f = b.open(rel)
        try:
            yield from iter_tar(f)
        finally:
            f.close()
    else:
        import io

        yield from iter_parquet(io.BytesIO(b.read(rel)))


def migrate_shard(src: str, m: dict, shard: dict, dst: str, target: int, fail_midway: bool = False) -> dict:
    t0 = time.perf_counter()
    out = Path(dst) / shard["path"]
    fields = target_fields(m["fields"], m["schema_version"], target)
    if m["format"] == "wds":
        w = TarShardWriter(out)
    else:
        w = ParquetShardWriter(out, fields, {"dataset": m["dataset"], "schema_version": target},
                               m.get("config", {}).get("row_group_bytes") or (32 << 20))
    keys = []
    for i, s in enumerate(_iter_source(src, m["format"], shard["path"])):
        if fail_midway and i >= shard["num_samples"] // 2:
            if m["format"] == "parquet":  # leave a partial .tmp, like a writer killed mid-file
                out.with_name(out.name + ".tmp").write_bytes(b"PAR1 partial")
            raise SimulatedCrash(f"simulated crash in the middle of {shard['path']}")
        w.add(to_version(s, target, compute_qc=True))
        keys.append(s["__key__"])
    res = w.close()
    return {"path": shard["path"], "split": shard["split"], **res, "first_key": keys[0], "last_key": keys[-1],
            "keys_sha256": mf.keys_digest(keys), "groups": shard["groups"], "source_sha256": shard["sha256"],
            "seconds": round(time.perf_counter() - t0, 3)}


def _load_ckpt(p: Path, src_m: dict, target: int) -> dict:
    if p.exists():
        c = json.loads(p.read_text())
        if c.get("target_schema") != target or c.get("dataset") != src_m["dataset"] \
                or c.get("format") != src_m["format"]:
            raise ValueError(f"checkpoint {p} belongs to a different migration")
        return c
    return {"dataset": src_m["dataset"], "format": src_m["format"], "target_schema": target, "done": {}}


def migrate(src: str, dst: str | Path, target: int = 2, version: str | None = None, workers: int = 1,
            crash_after: int | None = None) -> dict:
    t0 = time.perf_counter()
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    m = mf.load(blobs_for(src))
    if m["schema_version"] >= target:
        raise ValueError(f"source is schema v{m['schema_version']}, nothing to migrate to v{target}")
    ckpt_path = dst / CHECKPOINT
    ckpt = _load_ckpt(ckpt_path, m, target)
    done = ckpt["done"]
    todo, reused = [], 0
    for s in m["shards"]:
        d = done.get(s["path"])
        out = dst / s["path"]
        if d and d["source_sha256"] == s["sha256"] and out.exists() and out.stat().st_size == d["bytes"]:
            reused += 1
        else:
            todo.append(s)
    listed = {s["path"] for s in m["shards"]}
    for stale in sorted(set(done) - listed):
        (dst / stale).unlink(missing_ok=True)
        del done[stale]

    def record(entry: dict) -> None:
        done[entry["path"]] = entry
        atomic_write_bytes(ckpt_path, (json.dumps(ckpt, indent=1, sort_keys=True) + "\n").encode())

    migrated = 0
    if workers <= 1 or crash_after is not None:
        for s in todo:
            if crash_after is not None and migrated == crash_after:
                migrate_shard(src, m, s, str(dst), target, fail_midway=True)  # raises SimulatedCrash
            record(migrate_shard(src, m, s, str(dst), target))
            migrated += 1
    else:
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(migrate_shard, src, m, s, str(dst), target) for s in todo]
            for fut in as_completed(futs):
                record(fut.result())
                migrated += 1

    shards = [{k: v for k, v in done[s["path"]].items() if k not in ("source_sha256", "seconds")}
              for s in m["shards"]]
    lineage = {"parent": {"dataset_version": m["dataset_version"], "schema_version": m["schema_version"],
                          "content_digest": m["content_digest"]},
               "migration": {"from_schema": m["schema_version"], "to_schema": target, "changes": CHANGES_1_TO_2},
               "source": m.get("lineage", {})}
    new = mf.build(m["dataset"], version or f"{m['dataset_version']}-s{target}", target, m["format"],
                   target_fields(m["fields"], m["schema_version"], target), shards, lineage, m.get("config"))
    mf.write(dst, new)
    return {"source_shards": len(m["shards"]), "migrated_now": migrated, "reused": reused,
            "samples": new["num_samples"], "bytes_out": new["bytes"], "content_digest": new["content_digest"],
            "seconds": round(time.perf_counter() - t0, 3),
            "shard_seconds": sorted(done[p].get("seconds", 0.0) for p in listed)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rdqa.shards.migrate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="source variant (directory or s3://...) with manifest.json")
    ap.add_argument("dst", help="output directory (local)")
    ap.add_argument("--target", type=int, default=2)
    ap.add_argument("--version")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--crash-after", type=int, help="testing: crash in the middle of the shard after N shards")
    a = ap.parse_args(argv)
    try:
        r = migrate(a.src, a.dst, a.target, a.version, a.workers, a.crash_after)
    except SimulatedCrash as e:
        print(f"crashed: {e}")
        return 1
    print(json.dumps({k: v for k, v in r.items() if k != "shard_seconds"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
