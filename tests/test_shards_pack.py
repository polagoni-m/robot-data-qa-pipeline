import json

import numpy as np
import pytest

from rdqa.shards import manifest as mf
from rdqa.shards.blobio import sha256_file
from rdqa.shards.packer import Packer, PackError
from rdqa.shards.reader import PerFileDataset, ShardIterable, collate, iter_samples, write_per_file
from rdqa.shards.schema import dumps, field_names
from rdqa.shards.sources import synthetic_samples
from shards_util import make_variants


def _samples_by_key(loc):
    return {s["__key__"]: s for s in iter_samples(loc)}


def test_pack_is_deterministic(tmp_path):
    a = make_variants(tmp_path / "a")
    b = make_variants(tmp_path / "b")
    for f in a:
        assert (a[f] / "manifest.json").read_bytes() == (b[f] / "manifest.json").read_bytes()
        m = mf.parse((a[f] / "manifest.json").read_bytes())
        for s in m["shards"]:
            assert sha256_file(a[f] / s["path"]) == s["sha256"] == sha256_file(b[f] / s["path"])


def test_shard_target_size_and_split_purity(tmp_path):
    v = make_variants(tmp_path, target_bytes=6000)
    m = mf.parse((v["wds"] / "manifest.json").read_bytes())
    assert m["num_shards"] > 3 and m["num_samples"] == 30
    for s in m["shards"]:
        # tar adds an end-of-archive marker and pads to 10 KiB records; the sample payload respects the target
        assert s["bytes"] <= 6000 + 10240 or s["num_samples"] == 1
        assert s["path"].startswith(s["split"] + "/")
    groups = {}
    for s in m["shards"]:
        for g in s["groups"]:
            groups.setdefault(g, set()).add(s["split"])
    assert all(len(sp) == 1 for sp in groups.values())
    assert set(m["splits"]) == {"train", "val", "test"}
    assert sum(sp["num_samples"] for sp in m["splits"].values()) == 30


def test_manifest_fields_and_parquet_table(tmp_path):
    import pyarrow.parquet as pq

    v = make_variants(tmp_path)
    for f, d in v.items():
        m = mf.parse((d / "manifest.json").read_bytes())
        assert m["schema_version"] == 1 and m["format"] == f and m["lineage"] == {"source": "synthetic"}
        assert m["content_digest"] == mf.content_digest(m["shards"])
        t = pq.read_table(d / "manifest.parquet").to_pylist()
        assert [r["sha256"] for r in t] == [s["sha256"] for s in m["shards"]]
        assert sum(r["num_samples"] for r in t) == m["num_samples"]
        if f == "parquet":
            assert all(s["row_groups"] >= 1 for s in m["shards"])


def test_wds_and_parquet_hold_identical_samples(tmp_path):
    v = make_variants(tmp_path)
    a, b = _samples_by_key(v["wds"]), _samples_by_key(v["parquet"])
    assert a.keys() == b.keys() and len(a) == 30
    for k in a:
        assert a[k] == b[k]
    # optional field: some samples have no lidar
    assert any("lidar.npy" not in s for s in a.values())


def test_packer_refuses_duplicates_and_leakage(tmp_path):
    p = Packer(tmp_path / "x", "synthetic", "v1", 1, "wds", field_names("synthetic", 1), 10_000)
    s = next(synthetic_samples())
    p.add(s)
    with pytest.raises(PackError, match="duplicate"):
        p.add(s)
    other = dict(s, **{"__key__": "synthetic/g000/999999"})
    meta = json.loads(s["meta.json"])
    meta["split"] = "val"
    other["meta.json"] = dumps(meta)
    with pytest.raises(PackError, match="leakage"):
        p.add(other)
    p.abort()


def test_webdataset_library_reads_our_tars(tmp_path):
    wds = pytest.importorskip("webdataset")
    v = make_variants(tmp_path, fmts=("wds",))
    m = mf.parse((v["wds"] / "manifest.json").read_bytes())
    urls = [str(v["wds"] / s["path"]) for s in m["shards"]]
    got = {x["__key__"]: x for x in wds.WebDataset(urls, shardshuffle=False, empty_check=False)}
    ours = _samples_by_key(v["wds"])
    assert got.keys() == ours.keys()
    k = next(iter(ours))
    assert got[k]["image.png"] == ours[k]["image.png"]


@pytest.mark.parametrize("fmt", ["wds", "parquet"])
@pytest.mark.parametrize("workers", [0, 2])
def test_dataloader_yields_every_sample_once(tmp_path, fmt, workers):
    import torch

    v = make_variants(tmp_path, fmts=(fmt,))
    ds = ShardIterable(v[fmt], buffer=8 if workers else 0, shuffle_shards=bool(workers), seed=1)
    dl = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=workers, collate_fn=collate)
    keys = [k for b in dl for k in b["__key__"]]
    assert sorted(keys) == sorted(_samples_by_key(v[fmt]))
    b = next(iter(dl))
    assert b["image.png"].dtype == torch.uint8 and b["image.png"].shape[1:] == (16, 32, 3)


def test_shuffle_buffer_changes_order_not_content(tmp_path):
    v = make_variants(tmp_path, fmts=("wds",))
    plain = [s["__key__"] for s in ShardIterable(v["wds"], decode=False)]
    shuf = [s["__key__"] for s in ShardIterable(v["wds"], buffer=16, seed=3, decode=False)]
    assert sorted(plain) == sorted(shuf) and plain != shuf


def test_split_filter_and_per_file_baseline(tmp_path):
    v = make_variants(tmp_path, fmts=("wds",))
    val = [s["__key__"] for s in ShardIterable(v["wds"], splits=["val"], decode=False)]
    assert val and all(k.split("/")[1] == "g004" for k in val)
    info = write_per_file(iter_samples(v["wds"]), tmp_path / "perfile")
    assert info["samples"] == 30
    ds = PerFileDataset(tmp_path / "perfile")
    x = ds[0]
    ref = next(iter(ShardIterable(v["wds"])))
    assert x["__key__"] == ref["__key__"] and np.array_equal(x["image.png"], ref["image.png"])


def test_s3_client_is_per_process():
    from rdqa.shards.blobio import S3Blobs

    b = S3Blobs("s3://bucket/prefix")
    c1 = b.c
    assert b.c is c1
    b._pid = -1  # as seen from a forked DataLoader worker
    assert b.c is not c1


def test_s3_delete_prefix_matches_whole_path_component():
    import os

    from rdqa.shards.blobio import S3Blobs

    class FakeS3:
        def __init__(self):
            self.prefixes, self.deleted = [], []

        def list_object_versions(self, Bucket, Prefix, **kw):
            self.prefixes.append(Prefix)
            keys = ["d/v001/a.tar", "d/v0010/b.tar"]
            return {"Versions": [{"Key": k, "VersionId": "1"} for k in keys if k.startswith(Prefix)]}

        def delete_objects(self, Bucket, Delete):
            self.deleted += [o["Key"] for o in Delete["Objects"]]

    b = S3Blobs("s3://bucket/d/v001")
    b._c, b._pid = FakeS3(), os.getpid()
    assert b.delete_prefix() == 1
    assert b._c.prefixes == ["d/v001/"] and b._c.deleted == ["d/v001/a.tar"]
