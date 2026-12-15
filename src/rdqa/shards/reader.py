"""Readers: a compatibility reader over any schema version, PyTorch datasets over WebDataset and
Parquet shards (local or S3), and a one-file-per-field baseline.

``ShardIterable`` splits *units* across DataLoader workers: a unit is a tar shard, or a (Parquet file,
row group) pair. With fewer units than workers, the extra workers get nothing to do. Optional
shard-order shuffle (per epoch) and a sample shuffle buffer (applied to raw samples before decoding).
"""

from __future__ import annotations

import io
import json
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from . import manifest as mf
from .blobio import S3Blobs, blobs_for, pyarrow_s3fs
from .formats import iter_parquet, iter_tar
from .schema import to_version


# --------------------------------------------------------------------------- compatibility reader
def iter_shard(blobs, fmt: str, rel: str, row_groups=None) -> Iterator[dict]:
    if fmt == "wds":
        f = blobs.open(rel)
        try:
            yield from iter_tar(f)
        finally:
            f.close()
    else:
        src = str(blobs.path(rel)) if hasattr(blobs, "path") else io.BytesIO(blobs.read(rel))
        yield from iter_parquet(src, row_groups)


def iter_samples(location: str | Path, as_version: int | None = None, compute_qc: bool = False,
                 splits: list[str] | None = None) -> Iterator[dict]:
    """All samples of a variant, converted to ``as_version`` (v1 readers keep working on v2 data, and
    v1 data can be read as v2; ``compute_qc`` fills v2's qc_score when upgrading on the fly)."""
    b = blobs_for(location)
    m = mf.load(b)
    for s in m["shards"]:
        if splits and s["split"] not in splits:
            continue
        for x in iter_shard(b, m["format"], s["path"]):
            yield to_version(x, as_version, compute_qc) if as_version else x


class V1Reader:
    """The sample parser as written for schema v1 (kept unchanged): it needs ``labels.json`` and a
    ``schema_version`` of 1. Fed through ``iter_samples(..., as_version=1)`` it reads v2 data too."""

    def parse(self, s: dict) -> dict:
        meta = json.loads(s["meta.json"])
        if meta["schema_version"] != 1:
            raise ValueError(f"V1Reader cannot read schema {meta['schema_version']}")
        return {"key": s["__key__"], "labels": json.loads(s["labels.json"]), "split": meta["split"],
                "group": meta["group"], "qc_passed": meta["qc"]["passed"]}


# --------------------------------------------------------------------------- decoding
def decode_field(name: str, data: bytes):
    ext = name.rsplit(".", 1)[-1]
    if ext == "png":
        import cv2

        a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return None if a is None else a[:, :, ::-1].copy()  # BGR -> RGB, HWC uint8
    if ext == "npy":
        return np.load(io.BytesIO(data), allow_pickle=False)
    if ext == "json":
        return json.loads(data)
    return data


def decode(sample: dict) -> dict:
    out = {"__key__": sample["__key__"], "__bytes__": sum(len(v) for k, v in sample.items() if k != "__key__")}
    for k, v in sample.items():
        if k != "__key__":
            out[k] = decode_field(k, v)
    return out


def collate(batch: list[dict]) -> dict:
    import torch

    out: dict = {}
    fields = sorted({k for b in batch for k in b})
    for f in fields:
        vals = [b.get(f) for b in batch]
        if all(isinstance(v, np.ndarray) for v in vals) and len({v.shape for v in vals}) == 1:
            out[f] = torch.from_numpy(np.stack(vals))
        elif all(isinstance(v, np.ndarray) or v is None for v in vals):
            out[f] = [None if v is None else torch.from_numpy(v) for v in vals]
        else:
            out[f] = vals
    return out


def shuffle_buffer(it: Iterator[dict], size: int, rng: random.Random) -> Iterator[dict]:
    buf: list[dict] = []
    for x in it:
        if len(buf) < size:
            buf.append(x)
            continue
        i = rng.randrange(size)
        yield buf[i]
        buf[i] = x
    rng.shuffle(buf)
    yield from buf


# --------------------------------------------------------------------------- torch datasets
def _torch_base():
    import torch.utils.data as tud

    return tud.IterableDataset, tud.Dataset


class ShardIterable(_torch_base()[0]):
    def __init__(self, location: str | Path, splits: list[str] | None = None, shuffle_shards: bool = False,
                 buffer: int = 0, seed: int = 0, decode: bool = True, as_version: int | None = None):
        super().__init__()
        self.location = str(location)
        self.blobs = blobs_for(self.location)
        self.m = mf.load(self.blobs)
        self.fmt = self.m["format"]
        shards = [s for s in self.m["shards"] if not splits or s["split"] in splits]
        if self.fmt == "wds":
            self.units = [(s["path"], None) for s in shards]
        else:
            self.units = [(s["path"], rg) for s in shards for rg in range(s.get("row_groups") or 1)]
        self.shuffle_shards, self.buffer, self.seed = shuffle_shards, buffer, seed
        self.decode, self.as_version = decode, as_version
        self.epoch = 0
        self.num_samples = sum(s["num_samples"] for s in shards)
        self._pf: dict = {}

    def set_epoch(self, e: int) -> None:
        self.epoch = e

    def _parquet_unit(self, rel: str, rg: int) -> Iterator[dict]:
        import pyarrow.parquet as pq

        pf = self._pf.get(rel)
        if pf is None:
            if isinstance(self.blobs, S3Blobs):
                fs = self._pf.setdefault("__fs__", pyarrow_s3fs())
                pf = pq.ParquetFile(fs.open_input_file(f"{self.blobs.bucket}/{self.blobs.key(rel)}"))
            else:
                pf = pq.ParquetFile(str(self.blobs.path(rel)))
            self._pf[rel] = pf
        yield from iter_parquet(pf, [rg])

    def _raw(self, units) -> Iterator[dict]:
        for rel, rg in units:
            if self.fmt == "wds":
                yield from iter_shard(self.blobs, "wds", rel)
            else:
                yield from self._parquet_unit(rel, rg)

    def __iter__(self):
        import torch.utils.data as tud

        wi = tud.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        units = list(self.units)
        if self.shuffle_shards:
            random.Random(self.seed * 1000 + self.epoch).shuffle(units)
        it = self._raw(units[wid::nw])
        if self.buffer > 0:
            it = shuffle_buffer(it, self.buffer, random.Random((self.seed * 1000 + self.epoch) * 64 + wid))
        for s in it:
            if self.as_version:
                s = to_version(s, self.as_version)
            yield decode(s) if self.decode else s


class PerFileDataset(_torch_base()[1]):
    """Same samples, one file / object per field: ``<root>/<key>.<field>``; index in ``_index.json``."""

    def __init__(self, location: str | Path, decode: bool = True):
        self.location = str(location)
        self.blobs = blobs_for(self.location)
        self.index = json.loads(self.blobs.read("_index.json"))
        self.decode = decode

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        key, fields = self.index[i]
        s = {"__key__": key}
        for f in fields:
            s[f] = self.blobs.read(f"{key}.{f}")
        return decode(s) if self.decode else s


def write_per_file(samples, out_dir: str | Path) -> dict:
    """Extract samples to one file per field (the per-file baseline layout)."""
    out = Path(out_dir)
    index, nbytes = [], 0
    for s in samples:
        fields = sorted(k for k in s if not k.startswith("__"))
        for f in fields:
            p = out / f"{s['__key__']}.{f}"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(s[f])
            nbytes += len(s[f])
        index.append([s["__key__"], fields])
    (out / "_index.json").write_text(json.dumps(index))
    return {"samples": len(index), "files": sum(len(x[1]) for x in index), "bytes": nbytes}
