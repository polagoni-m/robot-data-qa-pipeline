import json
import shutil

import pytest

from rdqa.shards import manifest as mf
from rdqa.shards.migrate import CHECKPOINT, SimulatedCrash, migrate
from rdqa.shards.packer import Packer, pack
from rdqa.shards.reader import ShardIterable, V1Reader, iter_samples
from rdqa.shards.schema import downgrade_2_to_1, field_names, qc_score, to_version, upgrade_1_to_2
from rdqa.shards.sources import synthetic_samples
from rdqa.shards.verify import verify
from shards_util import make_variants


def _m(d):
    return mf.parse((d / "manifest.json").read_bytes())


def test_schema_roundtrip_is_byte_exact():
    for s in synthetic_samples():
        v2 = upgrade_1_to_2(s)
        assert "labels.json" not in v2 and v2["annotations.json"] == s["labels.json"]
        meta = json.loads(v2["meta.json"])
        assert meta["schema_version"] == 2 and 0.0 <= meta["qc_score"] <= 1.0
        assert downgrade_2_to_1(v2) == s
        assert to_version(v2, 2) is v2
    assert qc_score(None) == 0.0 and qc_score(b"not a png") == 0.0


@pytest.mark.parametrize("fmt", ["wds", "parquet"])
def test_migration_v1_to_v2(tmp_path, fmt):
    src = make_variants(tmp_path / "src", fmts=(fmt,))[fmt]
    dst = tmp_path / "v2"
    r = migrate(str(src), dst)
    m1, m2 = _m(src), _m(dst)
    assert m2["schema_version"] == 2 and r["migrated_now"] == m1["num_shards"] and r["reused"] == 0
    assert m2["num_samples"] == m1["num_samples"] and "annotations.json" in m2["fields"]
    assert m2["lineage"]["parent"]["content_digest"] == m1["content_digest"]
    assert verify(str(dst))["ok"]
    for s in iter_samples(dst):
        assert json.loads(s["meta.json"])["qc_score"] is not None
    if fmt == "parquet":
        import pyarrow.parquet as pq

        t = pq.read_table(dst / m2["shards"][0]["path"])
        assert "qc_score" in t.column_names and "annotations" in t.column_names and "labels" not in t.column_names


@pytest.mark.parametrize("fmt", ["wds", "parquet"])
def test_crash_resume_gives_same_result_as_clean_run(tmp_path, fmt):
    src = make_variants(tmp_path / "src", fmts=(fmt,))[fmt]
    clean = tmp_path / "clean"
    migrate(str(src), clean)
    dst = tmp_path / "resumed"
    with pytest.raises(SimulatedCrash):
        migrate(str(src), dst, crash_after=3)
    ck = json.loads((dst / CHECKPOINT).read_text())
    assert len(ck["done"]) == 3 and not (dst / "manifest.json").exists()
    r = migrate(str(src), dst)
    assert r["reused"] == 3 and r["migrated_now"] == _m(src)["num_shards"] - 3
    assert (dst / "manifest.json").read_bytes() == (clean / "manifest.json").read_bytes()
    assert verify(str(dst))["ok"]
    assert not list(dst.rglob("*.tmp"))


def test_rerun_is_idempotent_and_incremental(tmp_path):
    src = make_variants(tmp_path / "src", fmts=("wds",))["wds"]
    dst = tmp_path / "v2"
    migrate(str(src), dst)
    before = {p: p.stat().st_mtime_ns for p in dst.rglob("*.tar")}
    man = (dst / "manifest.json").read_bytes()
    r = migrate(str(src), dst)
    assert r["migrated_now"] == 0 and r["reused"] == _m(src)["num_shards"]
    assert {p: p.stat().st_mtime_ns for p in dst.rglob("*.tar")} == before
    assert (dst / "manifest.json").read_bytes() == man
    # the v1 dataset gets one more group (new shards); only those are migrated
    src2 = tmp_path / "src2"
    shutil.copytree(src, src2)
    packer = Packer(src2, "synthetic", "v001", 1, "wds", field_names("synthetic", 1), 6000)
    pack(synthetic_samples(n_groups=7), [packer], lineage={"source": "synthetic"})
    r = migrate(str(src2), dst)
    assert r["migrated_now"] == _m(src2)["num_shards"] - _m(src)["num_shards"] + _changed(src, src2)
    assert verify(str(dst))["ok"] and _m(dst)["num_samples"] == 35


def _changed(a, b):
    ma = {s["path"]: s["sha256"] for s in _m(a)["shards"]}
    return sum(1 for s in _m(b)["shards"] if s["path"] in ma and ma[s["path"]] != s["sha256"])


def test_compat_reader_keeps_v1_readers_working(tmp_path):
    src = make_variants(tmp_path / "src", fmts=("wds",))["wds"]
    dst = tmp_path / "v2"
    migrate(str(src), dst)
    old = V1Reader()
    raw_v2 = next(iter_samples(dst))
    with pytest.raises((KeyError, ValueError)):
        old.parse(raw_v2)  # a v1 reader on raw v2 data breaks ...
    via_compat = [old.parse(s) for s in iter_samples(dst, as_version=1)]  # ... and works through the shim
    original = [old.parse(s) for s in iter_samples(src)]
    assert via_compat == original
    # v2 data downgraded through the compat reader is byte-identical to the v1 shards
    assert list(iter_samples(dst, as_version=1)) == list(iter_samples(src))
    # and a v2 consumer can read v1 data, computing qc_score on the fly
    up = next(iter_samples(src, as_version=2, compute_qc=True))
    assert json.loads(up["meta.json"])["qc_score"] == json.loads(raw_v2["meta.json"])["qc_score"]
    # torch dataset with the same shim
    keys = [s["__key__"] for s in ShardIterable(dst, as_version=1, decode=False)]
    assert len(keys) == 30
