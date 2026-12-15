"""CLI: ``python -m rdqa.shards {pack,upload,verify,migrate} ...``"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from ..config import REPO_ROOT, get_settings, load_params
from . import FORMATS
from .packer import Packer, pack, variant_dir
from .schema import field_names


def _md5(p: Path) -> str | None:
    return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None


def _git() -> dict:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=REPO_ROOT, capture_output=True,
                                    text=True).stdout.strip())
        return {"code_commit": rev, "code_dirty": dirty}
    except Exception:
        return {}


def dvc_lineage(p12_data: Path, used: list[str]) -> dict:
    """md5 of the P12 files this packer read vs the md5 recorded for them in dvc.lock."""
    lock = yaml.safe_load((REPO_ROOT / "dvc.lock").read_text())
    rec = {}
    for st in lock.get("stages", {}).values():
        for o in st.get("outs", []):
            rec[o["path"]] = o.get("md5")
    out = {}
    for rel in used:
        got = _md5(p12_data.parent / rel)
        out[rel] = {"dvc_lock_md5": rec.get(rel), "read_md5": got, "match": got is not None and got == rec.get(rel)}
    return out


def cmd_pack(a) -> int:
    s = get_settings()
    params = load_params()
    lineage: dict = {"tool": "rdqa.shards", **_git()}
    t0 = time.perf_counter()
    if a.dataset == "kitti":
        from .sources import kitti_drive_splits, kitti_samples

        splits = kitti_drive_splits(params)
        if a.drives:
            splits = {d: splits[d] for d in a.drives}
        autolabels = None
        p12_data = Path(a.p12_data).expanduser() if a.p12_data else None
        if p12_data and (p12_data / "autolabels" / "autolabels.json").exists():
            autolabels = json.loads((p12_data / "autolabels" / "autolabels.json").read_text())
            lineage["dvc"] = dvc_lineage(p12_data, ["data/autolabels/autolabels.json"])
        lineage.update({"source_root": "$RDQA_KITTI_ROOT", "p12_minio": {"bucket": "rdqa-raw",
                        "object_key": "kitti/<drive>/<index:010d>.png (sha256 = meta.source.image_sha256)"},
                        "labels": "boxes_2d: rdqa.kitti.reference_boxes (params.yaml kitti.ref); boxes_3d: "
                                  "tracklet_labels.xml; autolabels_2d: P12 auto-labels (train drives only)"})
        samples = kitti_samples(s.kitti_root, splits, lineage, params["kitti"]["ref"], autolabels,
                                params["qc"]["image"], a.max_per_drive)
    elif a.dataset == "lerobot":
        from .sources import lerobot_samples

        lineage.update({"source_root": "$RDQA_LEROBOT_ROOT", "p12_minio": {
            "bucket": "rdqa-raw", "object_key": "lerobot/<dataset>/episodes/episode_<ep:06d>.parquet"}})
        samples = lerobot_samples(s.lerobot_root, lineage, a.max_episodes)
    else:
        from .sources import synthetic_samples

        samples = synthetic_samples(n_groups=a.max_episodes or 6)
    packers = [Packer(variant_dir(a.out, a.dataset, a.version, f), a.dataset, a.version, 1, f,
                      field_names(a.dataset, 1), int(a.target_mb * (1 << 20)), int(a.row_group_mb * (1 << 20)))
               for f in a.formats]
    ms = pack(samples, packers, lineage)
    dt = time.perf_counter() - t0
    out = [{"format": m["format"], "location": str(variant_dir(a.out, a.dataset, a.version, m["format"])),
            "samples": m["num_samples"], "shards": m["num_shards"], "bytes": m["bytes"],
            "content_digest": m["content_digest"], "splits": {k: {kk: v[kk] for kk in ("num_samples", "num_shards",
                                                                                    "num_groups", "bytes")}
                                                                for k, v in m["splits"].items()}} for m in ms]
    r = {"dataset": a.dataset, "version": a.version, "target_mb": a.target_mb, "seconds": round(dt, 2),
         "variants": out}
    print(json.dumps(r, indent=1))
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(r, indent=1) + "\n")
    return 0


def cmd_upload(a) -> int:
    from .upload import upload

    r = upload(a.local, a.s3, a.workers)
    print(json.dumps({k: v for k, v in r.items() if k != "objects"}, indent=1))
    if a.receipt:
        Path(a.receipt).parent.mkdir(parents=True, exist_ok=True)
        Path(a.receipt).write_text(json.dumps(r, indent=1) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rdqa.shards")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="pack a source into WebDataset / Parquet shards with a manifest")
    p.add_argument("dataset", choices=["kitti", "lerobot", "synthetic"])
    p.add_argument("--out", required=True, help="output root; variants go to <out>/<dataset>/<version>/<format>")
    p.add_argument("--version", required=True)
    p.add_argument("--formats", nargs="+", default=list(FORMATS), choices=list(FORMATS))
    p.add_argument("--target-mb", type=float, default=128.0)
    p.add_argument("--row-group-mb", type=float, default=32.0)
    p.add_argument("--drives", nargs="*")
    p.add_argument("--max-per-drive", type=int)
    p.add_argument("--max-episodes", type=int)
    p.add_argument("--p12-data", help="P12 data/ directory (read-only) for auto-labels + DVC lineage")
    p.add_argument("--report")
    p.set_defaults(fn=cmd_pack)
    u = sub.add_parser("upload", help="upload a local variant to s3://bucket/prefix (manifest last)")
    u.add_argument("local")
    u.add_argument("s3")
    u.add_argument("--workers", type=int, default=8)
    u.add_argument("--receipt")
    u.set_defaults(fn=cmd_upload)
    v = sub.add_parser("verify", help="see python -m rdqa.shards.verify -h", add_help=False)
    v.set_defaults(fn=None)
    mg = sub.add_parser("migrate", help="see python -m rdqa.shards.migrate -h", add_help=False)
    mg.set_defaults(fn=None)
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "verify":
        from .verify import main as vmain

        return vmain(argv[1:])
    if argv and argv[0] == "migrate":
        from .migrate import main as mmain

        return mmain(argv[1:])
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
