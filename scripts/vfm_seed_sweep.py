"""Seed sensitivity: re-run the ViT-S linear probe (auto labels) and the SAM decoder fine-tune with other seeds.

Writes per-run results under $RDQA_RESULTS_DIR/vfm (point it at a scratch copy of results/ so the recorded
runs are not overwritten) and prints test numbers per seed; results/vfm/verify/seed_sensitivity.json holds
the numbers from one such run.

RDQA_RESULTS_DIR=/tmp/rdqa-res RDQA_DATA_DIR=/tmp/rdqa-data python scripts/vfm_seed_sweep.py --seeds 7 1 2
"""

from __future__ import annotations

import argparse
import copy
import json

from rdqa.config import get_settings, load_params
from rdqa.utils import setup_logging
from rdqa.vfm import sam_ft, train_det


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[7, 1, 2])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    setup_logging()
    settings, params = get_settings(), load_params()
    out: dict = {"probe_auto_test_map50": {}, "sam_tight": {}}
    for seed in args.seeds:
        p = copy.deepcopy(params)
        p["seed"] = seed
        r = train_det.run(settings, p, "probe", "auto", args.device, tag=f"seed{seed}-probe-auto")
        out["probe_auto_test_map50"][seed] = r["test"]["map50"]
        s = sam_ft.run(settings, p, args.device)
        zs, ft = s["zero_shot"]["test"]["tight"]["mean_iou"], s["fine_tuned"]["test"]["tight"]["mean_iou"]
        out["sam_tight"][seed] = {"zero_shot": zs, "fine_tuned": ft, "delta": round(ft - zs, 4)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
