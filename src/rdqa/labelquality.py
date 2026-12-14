"""Stage 2b: score auto-labels against a reference-checked audit subset.

The reference for the audit subset is the KITTI tracklet annotation projected to 2D (see kitti.py),
standing in for a hand-checked sample. Nothing here was checked by a person.
"""

from __future__ import annotations

import numpy as np

from .metrics import accumulate, evaluate_detections, prf_at
from .utils import read_json, write_json

THRESHOLDS = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]


def audit_subset(frame_ids: list[str], fraction: float, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    ids = sorted(frame_ids)
    k = max(1, int(round(fraction * len(ids))))
    return sorted(rng.choice(ids, size=k, replace=False).tolist())


def score(preds: dict, refs: dict, classes: list[str]) -> dict:
    per_class = evaluate_detections(preds, refs, classes)
    out = {"per_class": {}, "all_classes": []}
    for c, ms in per_class.items():
        acc = accumulate(ms)
        out["per_class"][c] = {
            "ap50": None if np.isnan(acc["ap"]) else round(acc["ap"], 4),
            "n_ref": acc["n_gt"],
            "by_threshold": [prf_at(ms, t) for t in THRESHOLDS],
        }
    pooled = [m for ms in per_class.values() for m in ms]
    out["all_classes"] = [prf_at(pooled, t) for t in THRESHOLDS]
    return out


def run(settings, params: dict) -> dict:
    preds = read_json(settings.data_dir / "autolabels" / "autolabels.json")
    ref_all = read_json(settings.data_dir / "reference" / "kitti_ref_boxes.json")
    pool = [k for k in preds if k in ref_all]
    audit = audit_subset(pool, params["autolabel"]["audit_fraction"], params["seed"])
    refs_audit = {k: ref_all[k]["boxes"] for k in audit}
    refs_pool = {k: ref_all[k]["boxes"] for k in pool}
    res = {
        "reference": "KITTI raw 3D tracklets projected to 2D boxes (stand-in for a hand-checked subset)",
        "iou_threshold": 0.5,
        "min_box_height_px": 25,
        "audit_frames": len(audit),
        "pool_frames": len(pool),
        "audit": score(preds, refs_audit, params["classes"]),
        "full_pool_for_comparison": score(preds, refs_pool, params["classes"]),
        "audit_frame_ids": audit,
    }
    res["selected_keep_score"] = select_thresholds(res["audit"], params["autolabel"]["keep_score"])
    write_json(settings.results_dir / "autolabel" / "label_quality.json", res)
    write_json(settings.data_dir / "autolabels" / "class_thresholds.json", res["selected_keep_score"])
    return res


def select_thresholds(audit: dict, default: float) -> dict[str, float]:
    """Per-class keep threshold = the audit threshold with the best F1 (ties -> higher threshold).

    Chosen on the audit subset of the auto-labelled pool only (never on the eval split)."""
    out = {}
    for c, v in audit["per_class"].items():
        rows = [r for r in v["by_threshold"] if r["n_gt"] > 0]
        out[c] = max(rows, key=lambda r: (r["f1"], r["threshold"]))["threshold"] if rows else default
    return out
