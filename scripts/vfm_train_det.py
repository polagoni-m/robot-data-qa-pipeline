"""Train the DINOv2 detector variants (linear probe, LoRA) on one or more label sets.

python scripts/vfm_train_det.py --methods probe lora --label-sets auto reference
"""

from __future__ import annotations

import argparse

from rdqa.config import get_settings, load_params
from rdqa.utils import setup_logging, write_json
from rdqa.vfm import train_det


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["probe", "lora"])
    ap.add_argument("--label-sets", nargs="+", default=["auto"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backbone", default=None, help="override vfm.det.backbone, e.g. facebook/dinov2-base")
    ap.add_argument("--prefix", default="dinov2", help="run name prefix, e.g. dinov2b for ViT-B")
    ap.add_argument("--lora-batch", type=int, default=None)
    ap.add_argument("--summary", default="summary.json")
    args = ap.parse_args()
    setup_logging()
    settings, params = get_settings(), load_params()
    if args.lora_batch:
        params["vfm"]["det"]["lora"]["batch"] = args.lora_batch
    out = {}
    for ls in args.label_sets:
        for m in args.methods:
            r = train_det.run(settings, params, m, ls, args.device, backbone=args.backbone,
                              tag=f"{args.prefix}-{m}-{ls}")
            out[r["name"]] = {"test_map50": r["test"]["map50"], "per_class": r["test"]["per_class"],
                              "val_map50_best": r["val_map50_best"], "best_epoch": r["best_epoch"],
                              "trainable_params": r["params"]["trainable"], "train_seconds": r["train_seconds"]}
    write_json(settings.results_dir / "vfm" / "det" / args.summary, out)


if __name__ == "__main__":
    main()
