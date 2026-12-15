"""Pack samples into size-targeted, split-pure shards and write the manifest.

- Shards roll over when adding the next sample would push them past ``target_shard_bytes`` (a single
  sample larger than the target gets a shard of its own).
- Every shard holds samples of one split only, and a group (KITTI drive / LeRobot episode) may appear
  in one split only; the packer refuses duplicate keys and cross-split groups instead of writing them.
- Sample keys are given by the source (``<dataset>/<group>/<index>``) and shards are written in the
  order the source yields samples, so the output is a pure function of the input.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from . import EXT, manifest
from .formats import ParquetShardWriter, TarShardWriter, payload_bytes, tar_size_estimate
from .schema import loads


class PackError(ValueError):
    pass


class Packer:
    def __init__(self, out_dir: str | Path, dataset: str, version: str, schema_version: int, fmt: str,
                 fields: list[str], target_shard_bytes: int, row_group_bytes: int = 32 << 20):
        if fmt not in EXT:
            raise ValueError(f"unknown format {fmt}")
        self.out = Path(out_dir)
        self.dataset, self.version, self.schema_version, self.fmt = dataset, version, schema_version, fmt
        self.fields = list(fields)
        self.target = int(target_shard_bytes)
        self.row_group_bytes = int(row_group_bytes)
        self._writers: dict[str, object] = {}
        self._cur: dict[str, dict] = {}
        self._next_idx: dict[str, int] = {}
        self._keys: set[str] = set()
        self._group_split: dict[str, str] = {}
        self.shards: list[dict] = []

    def _size(self, sample: dict) -> int:
        return tar_size_estimate(sample) if self.fmt == "wds" else payload_bytes(sample)

    def _open(self, split: str):
        i = self._next_idx.get(split, 0)
        self._next_idx[split] = i + 1
        rel = f"{split}/{split}-{i:05d}{EXT[self.fmt]}"
        if self.fmt == "wds":
            w = TarShardWriter(self.out / rel)
        else:
            w = ParquetShardWriter(self.out / rel, self.fields,
                                   {"dataset": self.dataset, "schema_version": self.schema_version},
                                   self.row_group_bytes)
        self._writers[split] = w
        self._cur[split] = {"path": rel, "split": split, "bytes_est": 0, "keys": [], "groups": set()}
        return w

    def _close(self, split: str) -> None:
        w = self._writers.pop(split, None)
        if w is None:
            return
        cur = self._cur.pop(split)
        res = w.close()
        self.shards.append({
            "path": cur["path"], "split": split, **res,
            "first_key": cur["keys"][0], "last_key": cur["keys"][-1],
            "keys_sha256": manifest.keys_digest(cur["keys"]), "groups": sorted(cur["groups"]),
        })

    def add(self, sample: dict) -> None:
        key = sample["__key__"]
        meta = loads(sample["meta.json"])
        split, group = meta["split"], meta["group"]
        if int(meta["schema_version"]) != self.schema_version:
            raise PackError(f"{key}: schema_version {meta['schema_version']} != {self.schema_version}")
        if key in self._keys:
            raise PackError(f"duplicate sample key {key}")
        prev = self._group_split.setdefault(group, split)
        if prev != split:
            raise PackError(f"group {group} is in split {prev} and {split} (leakage)")
        self._keys.add(key)
        size = self._size(sample)
        cur = self._cur.get(split)
        if cur is not None and cur["keys"] and cur["bytes_est"] + size > self.target:
            self._close(split)
            cur = None
        w = self._writers[split] if cur is not None else self._open(split)
        w.add(sample)
        c = self._cur[split]
        c["bytes_est"] += size
        c["keys"].append(key)
        c["groups"].add(group)

    def abort(self) -> None:
        for w in self._writers.values():
            w.abort()
        self._writers.clear()

    def finish(self, lineage: dict | None = None, extra_config: dict | None = None) -> dict:
        for split in sorted(self._writers):
            self._close(split)
        cfg = {"target_shard_bytes": self.target, "row_group_bytes": self.row_group_bytes if self.fmt == "parquet"
               else None, "shard_rule": "roll over before a sample would push the shard past the target",
               **(extra_config or {})}
        m = manifest.build(self.dataset, self.version, self.schema_version, self.fmt, self.fields, self.shards,
                           lineage, cfg)
        manifest.write(self.out, m)
        return m


def pack(samples: Iterable[dict], packers: list[Packer], lineage: dict | None = None,
         extra_config: dict | None = None) -> list[dict]:
    """Feed one pass over ``samples`` to several packers (e.g. WebDataset and Parquet at once)."""
    try:
        for s in samples:
            for p in packers:
                p.add(s)
    except BaseException:
        for p in packers:
            p.abort()
        raise
    return [p.finish(lineage, extra_config) for p in packers]


def variant_dir(root: str | Path, dataset: str, version: str, fmt: str) -> Path:
    return Path(root) / dataset / version / fmt
