"""Helpers for the shard tests: pack tiny synthetic datasets."""

from __future__ import annotations

from pathlib import Path

from rdqa.shards.packer import Packer, pack, variant_dir
from rdqa.shards.schema import field_names
from rdqa.shards.sources import synthetic_samples


def make_variants(root: Path, fmts=("wds", "parquet"), target_bytes: int = 6000, version: str = "v001",
                  **kw) -> dict[str, Path]:
    packers = [Packer(variant_dir(root, "synthetic", version, f), "synthetic", version, 1, f,
                      field_names("synthetic", 1), target_bytes, row_group_bytes=3000) for f in fmts]
    pack(synthetic_samples(**kw), packers, lineage={"source": "synthetic"})
    return {f: variant_dir(root, "synthetic", version, f) for f in fmts}
