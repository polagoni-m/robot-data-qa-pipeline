"""Shard codecs: WebDataset-style tar shards and Parquet shards, both written deterministically.

WebDataset convention: every member is ``<key>.<field>``; members of one sample are consecutive.
The key is everything before the first dot of the basename, so keys may contain ``/`` but the last
path component must not contain a dot. Tar headers are normalised (mtime 0, uid/gid 0, no user
names, mode 0444, USTAR format), so the same samples always produce the same bytes and SHA-256.

Parquet: one row per sample, one column per field (extension dropped: ``image.png`` -> ``image``),
plus ``__key__``, ``split`` and ``group`` columns. Image/point payloads are binary columns stored
uncompressed (PNG is already compressed; keeping the payload bytes the same as in the tar keeps the
format comparison fair); JSON columns are ZSTD-compressed strings. The field list, dataset and schema
version are stored in the Arrow schema metadata.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import BinaryIO

from .schema import codec_of, column_of, loads

BLOCK = 512


def split_member(name: str) -> tuple[str, str]:
    d, _, base = name.rpartition("/")
    stem, dot, field = base.partition(".")
    if not dot:
        raise ValueError(f"tar member without a field extension: {name}")
    return (f"{d}/{stem}" if d else stem), field


def check_key(key: str) -> None:
    last = key.rsplit("/", 1)[-1]
    if not key or "." in last or key.startswith("/") or "//" in key:
        raise ValueError(f"invalid sample key {key!r}")


def sample_fields(sample: dict) -> list[str]:
    return sorted(k for k in sample if not k.startswith("__") and sample[k] is not None)


def tar_size_estimate(sample: dict) -> int:
    return sum(BLOCK + -(-len(sample[f]) // BLOCK) * BLOCK for f in sample_fields(sample))


def payload_bytes(sample: dict) -> int:
    return sum(len(sample[f]) for f in sample_fields(sample))


class _HashingFile:
    def __init__(self, f: BinaryIO):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def write(self, b) -> int:
        self.h.update(b)
        self.n += len(b)
        return self.f.write(b)

    def tell(self) -> int:
        return self.n

    def flush(self) -> None:
        self.f.flush()


class TarShardWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_name(self.path.name + ".tmp")
        self._f = open(self.tmp, "wb")
        self._hf = _HashingFile(self._f)
        self._tf = tarfile.open(fileobj=self._hf, mode="w", format=tarfile.USTAR_FORMAT)
        self.keys: list[str] = []

    def add(self, sample: dict) -> None:
        key = sample["__key__"]
        check_key(key)
        for field in sample_fields(sample):
            data = sample[field]
            ti = tarfile.TarInfo(f"{key}.{field}")
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o444
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            self._tf.addfile(ti, io.BytesIO(data))
        self.keys.append(key)

    def close(self) -> dict:
        self._tf.close()
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()
        os.replace(self.tmp, self.path)
        return {"sha256": self._hf.h.hexdigest(), "bytes": self._hf.n, "num_samples": len(self.keys)}

    def abort(self) -> None:
        try:
            self._f.close()
        finally:
            self.tmp.unlink(missing_ok=True)


def iter_tar(fileobj: BinaryIO) -> Iterator[dict]:
    """Stream samples out of a tar (works on non-seekable streams such as an S3 response body)."""
    tf = tarfile.open(fileobj=fileobj, mode="r|")
    cur: dict | None = None
    for m in tf:
        if not m.isfile():
            continue
        key, field = split_member(m.name)
        data = tf.extractfile(m).read()
        # a repeated field under the same key starts a new sample (a back-to-back duplicate is kept
        # visible instead of silently overwriting the first copy)
        if cur is None or cur["__key__"] != key or field in cur:
            if cur is not None:
                yield cur
            cur = {"__key__": key}
        cur[field] = data
    if cur is not None:
        yield cur


def tar_keys(fileobj: BinaryIO) -> list[str]:
    """Sample keys in a tar, in order (a key appears twice if its sample is duplicated)."""
    tf = tarfile.open(fileobj=fileobj, mode="r|")
    keys, last, fields = [], None, set()
    for m in tf:
        if not m.isfile():
            continue
        key, field = split_member(m.name)
        if key != last or field in fields:
            keys.append(key)
            last, fields = key, set()
        fields.add(field)
    return keys


# --------------------------------------------------------------------------- Parquet
def _arrow_schema(fields: list[str], meta: dict, with_qc_score: bool):
    import pyarrow as pa

    cols = [pa.field("__key__", pa.string(), nullable=False), pa.field("split", pa.string()),
            pa.field("group", pa.string())]
    for f in fields:
        cols.append(pa.field(column_of(f), pa.string() if codec_of(f) == "json" else pa.binary()))
    if with_qc_score:
        cols.append(pa.field("qc_score", pa.float32()))
    md = {"rdqa.fields": json.dumps(fields), **{f"rdqa.{k}": str(v) for k, v in meta.items()}}
    return pa.schema(cols, metadata=md)


class ParquetShardWriter:
    def __init__(self, path: str | Path, fields: list[str], meta: dict, row_group_bytes: int = 32 << 20):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fields = list(fields)
        self.meta = dict(meta)
        self.with_qc = int(meta.get("schema_version", 1)) >= 2
        self.row_group_bytes = row_group_bytes
        self.rows: list[dict] = []
        self.keys: list[str] = []
        self.nbytes = 0

    def add(self, sample: dict) -> None:
        unknown = set(sample_fields(sample)) - set(self.fields)
        if unknown:
            raise ValueError(f"{sample['__key__']}: fields {sorted(unknown)} not in the shard schema")
        meta = loads(sample["meta.json"])
        row = {"__key__": sample["__key__"], "split": meta.get("split"), "group": meta.get("group")}
        for f in self.fields:
            v = sample.get(f)
            row[column_of(f)] = (v.decode() if v is not None else None) if codec_of(f) == "json" else v
        if self.with_qc:
            row["qc_score"] = meta.get("qc_score")
        self.rows.append(row)
        self.keys.append(sample["__key__"])
        self.nbytes += payload_bytes(sample)

    def close(self) -> dict:
        import pyarrow as pa
        import pyarrow.parquet as pq

        schema = _arrow_schema(self.fields, self.meta, self.with_qc)
        table = pa.Table.from_pylist(self.rows, schema=schema)
        n = len(self.rows)
        rg_rows = max(1, round(n * self.row_group_bytes / max(1, self.nbytes)))
        comp = {f.name: ("NONE" if pa.types.is_binary(f.type) else "ZSTD") for f in schema}
        tmp = self.path.with_name(self.path.name + ".tmp")
        pq.write_table(table, tmp, row_group_size=rg_rows, compression=comp, use_dictionary=False,
                       write_statistics=["__key__"])
        with open(tmp, "rb+") as f:
            h = hashlib.sha256(f.read()).hexdigest()
            os.fsync(f.fileno())  # durable before the rename, like the tar writer
        size = tmp.stat().st_size
        os.replace(tmp, self.path)
        n_rg = pq.ParquetFile(self.path).num_row_groups
        self.rows = []
        return {"sha256": h, "bytes": size, "num_samples": n, "row_groups": n_rg}

    def abort(self) -> None:
        self.rows = []


def parquet_fields(pf) -> list[str]:
    return json.loads(pf.schema_arrow.metadata[b"rdqa.fields"])


def iter_parquet(source, row_groups: Iterable[int] | None = None) -> Iterator[dict]:
    """Samples from a Parquet shard (``source``: path, seekable file object or ParquetFile)."""
    import pyarrow.parquet as pq

    pf = source if isinstance(source, pq.ParquetFile) else pq.ParquetFile(source)
    fields = parquet_fields(pf)
    cols = ["__key__"] + [column_of(f) for f in fields]
    for rg in (range(pf.num_row_groups) if row_groups is None else row_groups):
        t = pf.read_row_group(rg, columns=cols).to_pydict()
        for i, key in enumerate(t["__key__"]):
            s = {"__key__": key}
            for f in fields:
                v = t[column_of(f)][i]
                if v is not None:
                    s[f] = v.encode() if isinstance(v, str) else v
            yield s


def parquet_keys(source) -> list[str]:
    import pyarrow.parquet as pq

    return pq.read_table(source, columns=["__key__"])["__key__"].to_pylist()
