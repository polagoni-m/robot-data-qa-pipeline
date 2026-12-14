"""Sensitivity of the hours-saved ESTIMATE to what counts as a box a person would draw from scratch.

The review stage (rdqa.review.oracle) counts the boxes in the pool after review, which includes
auto-label false positives outside the queue. This script recomputes the same ESTIMATE with two
reference-based box counts instead. Inputs: results/autolabel/review_simulation.json, the KITTI
reference boxes and the auto-labels under data/. All per-action times are the assumed ones from
params.yaml; nothing here is measured.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml


def main(repo: Path) -> dict:
    params = yaml.safe_load((repo / "params.yaml").read_text())
    est = params["review_estimate"]
    sim = json.loads((repo / "results" / "autolabel" / "review_simulation.json").read_text())
    auto = json.loads((repo / "data" / "autolabels" / "autolabels.json").read_text())
    ref = json.loads((repo / "data" / "reference" / "kitti_ref_boxes.json").read_text())
    frames = len(auto)
    queued = sim["queued_frames_reviewed"]
    a = sim["actions"]
    assisted_s = (queued * est["frame_overhead_s"] + (a["accept"] + a["delete"]) * est["verify_box_s"]
                  + a["fix"] * est["fix_box_s"] + a["add"] * est["draw_box_s"])
    counts = {
        "pool_boxes_after_review (as reported)": round(
            (sim["hours_saved_ESTIMATE"]["manual_hours_estimate"] * 3600 - frames * est["frame_overhead_s"])
            / est["draw_box_s"]),
        "all_reference_boxes (incl. ignore regions)": sum(len(ref[k]["boxes"]) for k in auto),
        "non_ignored_reference_boxes": sum(sum(not b["ignore"] for b in ref[k]["boxes"]) for k in auto),
    }
    rows = {}
    for name, n in counts.items():
        manual_s = frames * est["frame_overhead_s"] + n * est["draw_box_s"]
        rows[name] = {"boxes": n, "manual_hours_estimate": round(manual_s / 3600, 3),
                      "assisted_hours_estimate": round(assisted_s / 3600, 3),
                      "saved_hours_estimate": round((manual_s - assisted_s) / 3600, 3)}
    out = {"note": "ESTIMATE from assumed per-action times; not measured. The assisted result is not "
                   "error-free: auto-labels outside the review queue are not checked (pool F1 after review "
                   f"{sim['pool_after']['f1']}).",
           "assumed_seconds": est, "frames": frames, "queued_frames": queued, "by_box_count": rows}
    dst = repo / "results" / "autolabel" / "hours_estimate_sensitivity.json"
    dst.write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")), indent=2))
