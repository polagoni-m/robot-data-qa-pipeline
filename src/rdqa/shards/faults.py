"""Shard-level fault injection for testing the verifier (operates on a local variant directory).

- ``flip_bytes``: flip bits at random offsets (bit rot / bad copy); size unchanged.
- ``truncate``: cut the file (interrupted upload or copy).
- ``drop``: delete the shard (lost object).
- ``duplicate_sample``: rewrite a shard with one of its samples appended again and update the manifest
  so size, checksum and count all agree (a buggy writer): only the duplicate-key check can catch it.
- ``duplicate_shard``: list a copy of a shard under a second name (re-run upload with a new name).
- ``leak_split``: list a copy of a shard under another split (a split-assignment bug).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from . import manifest as mf
from .formats import ParquetShardWriter, TarShardWriter, iter_parquet, iter_tar, parquet_fields

FAULTS = ("flip_bytes", "truncate", "drop", "duplicate_sample", "duplicate_shard", "leak_split")


def flip_bytes(path: str | Path, n: int = 4, seed: int = 0) -> list[int]:
    p = Path(path)
    data = bytearray(p.read_bytes())
    rng = np.random.default_rng(seed)
    offs = sorted(int(o) for o in rng.choice(len(data), size=min(n, len(data)), replace=False))
    for o in offs:
        data[o] ^= 0xFF
    p.write_bytes(bytes(data))
    return offs


def truncate(path: str | Path, keep_fraction: float = 0.5) -> int:
    p = Path(path)
    data = p.read_bytes()
    keep = int(len(data) * keep_fraction)
    p.write_bytes(data[:keep])
    return len(data) - keep


def drop(path: str | Path) -> None:
    Path(path).unlink()


def _rebuild(variant: Path, m: dict, shards: list[dict]) -> dict:
    new = mf.build(m["dataset"], m["dataset_version"], m["schema_version"], m["format"], m["fields"], shards,
                   m.get("lineage"), m.get("config"))
    mf.write(variant, new)
    return new


def duplicate_sample(variant: str | Path, shard_rel: str) -> str:
    variant = Path(variant)
    m = mf.parse((variant / mf.MANIFEST_JSON).read_bytes())
    p = variant / shard_rel
    if m["format"] == "wds":
        with open(p, "rb") as f:
            samples = list(iter_tar(f))
        w = TarShardWriter(p)
    else:
        import pyarrow.parquet as pq

        samples = list(iter_parquet(str(p)))
        w = ParquetShardWriter(p, parquet_fields(pq.ParquetFile(str(p))),
                               {"dataset": m["dataset"], "schema_version": m["schema_version"]})
    samples.append(dict(samples[0]))
    for s in samples:
        w.add(s)
    res = w.close()
    keys = [s["__key__"] for s in samples]
    shards = []
    for s in m["shards"]:
        if s["path"] == shard_rel:
            s = {**s, **res, "keys_sha256": mf.keys_digest(keys), "last_key": keys[-1]}
        shards.append(s)
    _rebuild(variant, m, shards)
    return samples[0]["__key__"]


def _copy_listed(variant: Path, shard_rel: str, new_split: str | None) -> str:
    m = mf.parse((variant / mf.MANIFEST_JSON).read_bytes())
    src = next(s for s in m["shards"] if s["path"] == shard_rel)
    split = new_split or src["split"]
    ext = Path(shard_rel).suffix
    rel = f"{split}/{split}-dup{ext}"
    (variant / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(variant / shard_rel, variant / rel)
    _rebuild(variant, m, m["shards"] + [{**src, "path": rel, "split": split}])
    return rel


def duplicate_shard(variant: str | Path, shard_rel: str) -> str:
    return _copy_listed(Path(variant), shard_rel, None)


def leak_split(variant: str | Path, shard_rel: str, other_split: str) -> str:
    return _copy_listed(Path(variant), shard_rel, other_split)


def inject(variant: str | Path, fault: str, shard_rel: str, seed: int = 0, other_split: str = "leak") -> dict:
    variant = Path(variant)
    p = variant / shard_rel
    if fault == "flip_bytes":
        return {"offsets": flip_bytes(p, seed=seed)}
    if fault == "truncate":
        return {"bytes_removed": truncate(p)}
    if fault == "drop":
        drop(p)
        return {}
    if fault == "duplicate_sample":
        return {"duplicated_key": duplicate_sample(variant, shard_rel)}
    if fault == "duplicate_shard":
        return {"copy": duplicate_shard(variant, shard_rel)}
    if fault == "leak_split":
        return {"copy": leak_split(variant, shard_rel, other_split)}
    raise ValueError(fault)
