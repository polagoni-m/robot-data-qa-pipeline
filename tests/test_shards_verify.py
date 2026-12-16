import json
import subprocess
import sys

import pytest

from rdqa.shards import faults
from rdqa.shards import manifest as mf
from rdqa.shards.verify import CHECKSUM, DUPLICATE, LEAKAGE, MANIFEST, MISSING, PARSE, SIZE, main, verify
from shards_util import make_variants


def _first_shard(d, split="train"):
    m = mf.parse((d / "manifest.json").read_bytes())
    return next(s["path"] for s in m["shards"] if s["split"] == split)


@pytest.fixture(params=["wds", "parquet"])
def variant(request, tmp_path):
    return make_variants(tmp_path, fmts=(request.param,))[request.param]


def test_clean_variant_passes(variant):
    r = verify(str(variant))
    assert r["ok"] and r["exit_code"] == 0 and r["shards_read"] == r["shards_listed"]
    assert main([str(variant)]) == 0


# fault -> bits that must be set in the exit code
EXPECTED = {
    "flip_bytes": CHECKSUM,
    "truncate": SIZE | CHECKSUM,
    "drop": MISSING,
    "duplicate_sample": DUPLICATE,
    "duplicate_shard": DUPLICATE,
    "leak_split": LEAKAGE,
}


@pytest.mark.parametrize("fault", list(EXPECTED))
def test_each_injected_fault_is_caught(variant, fault):
    shard = _first_shard(variant)
    faults.inject(variant, fault, shard, seed=1, other_split="val")
    r = verify(str(variant))
    assert not r["ok"]
    assert r["exit_code"] & EXPECTED[fault] == EXPECTED[fault], (fault, r["failed_checks"], r["findings"])
    if fault == "duplicate_sample":  # the writer bug leaves size/checksum/count consistent
        assert r["exit_code"] == DUPLICATE
    if fault == "drop":
        assert r["exit_code"] == MISSING


def test_flip_bytes_is_caught_at_every_seed(tmp_path):
    v = make_variants(tmp_path, fmts=("wds",))["wds"]
    shard = _first_shard(v)
    for seed in range(5):
        faults.flip_bytes(v / shard, n=1, seed=seed)
        assert verify(str(v))["exit_code"] & CHECKSUM
        faults.flip_bytes(v / shard, n=1, seed=seed)  # flip back
        assert verify(str(v))["exit_code"] == 0


def test_damaged_tar_header_is_unreadable(tmp_path):
    v = make_variants(tmp_path, fmts=("wds",))["wds"]
    p = v / _first_shard(v)
    data = bytearray(p.read_bytes())
    data[10] ^= 0xFF  # inside the first member's name -> header checksum fails
    p.write_bytes(bytes(data))
    assert verify(str(v))["exit_code"] == CHECKSUM | PARSE


def test_quick_mode_catches_size_but_not_bitflips(variant):
    shard = _first_shard(variant)
    faults.flip_bytes(variant / shard, n=2)
    assert verify(str(variant), deep=False)["exit_code"] == 0
    faults.truncate(variant / shard, 0.5)
    assert verify(str(variant), deep=False)["exit_code"] == SIZE


def test_manifest_problems_exit_3(tmp_path):
    v = make_variants(tmp_path, fmts=("wds",))["wds"]
    p = v / "manifest.json"
    m = json.loads(p.read_text())
    m["shards"][0]["sha256"] = "0" * 64  # edited without updating content_digest
    p.write_text(json.dumps(m))
    assert verify(str(v))["exit_code"] == MANIFEST
    p.write_text("{not json")
    assert verify(str(v))["exit_code"] == MANIFEST
    p.unlink()
    assert verify(str(v))["exit_code"] == MANIFEST


def test_unlisted_file_is_a_warning_only(variant):
    (variant / "train" / "stray.tar").write_bytes(b"x")
    r = verify(str(variant))
    assert r["ok"] and any("stray" in w for w in r["warnings"])


def test_cli_exit_codes(tmp_path):
    v = make_variants(tmp_path, fmts=("wds",))["wds"]
    run = [sys.executable, "-m", "rdqa.shards.verify", str(v)]
    assert subprocess.run(run, capture_output=True).returncode == 0
    faults.drop(v / _first_shard(v))
    out = subprocess.run(run + ["--json", str(tmp_path / "r.json")], capture_output=True, text=True)
    assert out.returncode == MISSING and "missing" in out.stdout
    assert subprocess.run([sys.executable, "-m", "rdqa.shards.verify"], capture_output=True).returncode == 2


@pytest.mark.parametrize("edit", ["total", "split", "groups"])
def test_edited_totals_or_splits_are_invalid_manifest(tmp_path, edit):
    import json

    from rdqa.shards.packer import Packer, pack
    from rdqa.shards.schema import field_names
    from rdqa.shards.sources import synthetic_samples
    from rdqa.shards.verify import verify

    pack(synthetic_samples(), [Packer(tmp_path, "synthetic", "v1", 1, "wds", field_names("synthetic", 1), 20000)])
    m = json.loads((tmp_path / "manifest.json").read_text())
    if edit == "total":
        m["num_samples"] += 1
    elif edit == "split":
        m["splits"]["train"]["num_samples"] += 1
    else:
        m["splits"]["train"]["groups"].append("g999")
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    assert verify(str(tmp_path))["exit_code"] == 3
