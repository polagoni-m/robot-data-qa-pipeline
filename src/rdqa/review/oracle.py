"""Scripted reviewer that works the queue through the same service code as the web page.

It decides each action from the KITTI reference boxes, so it is a *simulated* reviewer: it shows the
effect of reviewing the mined frames, not how a person would perform. The time saving it reports is an
ESTIMATE from assumed per-action times (params.yaml -> review_estimate), not a measurement.
"""

from __future__ import annotations

import numpy as np

from ..catalog import session_factory
from ..metrics import iou_matrix
from ..utils import read_json, write_json
from .service import apply_review, frame_labels, list_queue


def oracle_actions(labels: list[dict], ref: list[dict], classes: list[str]) -> list[dict]:
    actions = []
    matched_ref = set()
    for lb in labels:
        cand = [(j, r) for j, r in enumerate(ref) if r["cls"] == lb["cls"]]
        if not cand:
            actions.append({"action": "delete", "label_id": lb["id"]})
            continue
        ious = iou_matrix(np.array([lb["box"]]), np.array([r["box"] for _, r in cand]))[0]
        k = int(np.argmax(ious))
        j, r = cand[k]
        if ious[k] >= 0.5 and j not in matched_ref:
            matched_ref.add(j)
            actions.append({"action": "accept", "label_id": lb["id"]})
        elif ious[k] >= 0.3 and j not in matched_ref and not r["ignore"]:
            matched_ref.add(j)
            actions.append({"action": "fix", "label_id": lb["id"], "box": r["box"]})
        elif r["ignore"] and ious[k] >= 0.5:
            actions.append({"action": "accept", "label_id": lb["id"]})  # look-alike / tiny object: leave it
        else:
            actions.append({"action": "delete", "label_id": lb["id"]})
    for j, r in enumerate(ref):
        if j not in matched_ref and not r["ignore"] and r["cls"] in classes:
            actions.append({"action": "add", "cls": r["cls"], "box": r["box"]})
    return actions


def _prf(preds: dict, refs: dict, classes) -> dict:
    from ..metrics import evaluate_detections, prf_at

    per = evaluate_detections(preds, refs, classes)
    pooled = [m for ms in per.values() for m in ms]
    return prf_at(pooled, 0.0)


def run(settings, params: dict) -> dict:
    classes = params["classes"]
    keep = params["autolabel"]["keep_score"]
    est = params["review_estimate"]
    ref_all = read_json(settings.data_dir / "reference" / "kitti_ref_boxes.json")
    auto = read_json(settings.data_dir / "autolabels" / "autolabels.json")
    Session = session_factory(settings.db_url)
    totals = {"accept": 0, "fix": 0, "delete": 0, "add": 0}
    after: dict[str, list[dict]] = {}
    with Session() as s:
        queue = list_queue(s, "pending")
        for it in queue:
            labels = frame_labels(s, it["asset_id"], min_score=params["mining"]["uncertain_low"])
            acts = oracle_actions(labels, ref_all[it["uid"]]["boxes"], classes)
            c = apply_review(s, it["asset_id"], "scripted-oracle", acts, classes)
            for k, v in c.items():
                totals[k] += v
            after[it["uid"]] = [{"cls": lb["cls"], "box": lb["box"], "score": 1.0}
                                for lb in frame_labels(s, it["asset_id"]) if lb["status"] != "auto"]
    q_ids = list(after)
    before_q = {k: [d for d in auto[k] if d["score"] >= keep] for k in q_ids}
    refs_q = {k: ref_all[k]["boxes"] for k in q_ids}
    pool_before = {k: [d for d in v if d["score"] >= keep] for k, v in auto.items()}
    pool_after = {**pool_before, **after}
    refs_pool = {k: ref_all[k]["boxes"] for k in auto}
    n_pool_boxes = sum(len(v) for v in pool_after.values())
    manual_s = len(auto) * est["frame_overhead_s"] + n_pool_boxes * est["draw_box_s"]
    hitl_s = (len(q_ids) * est["frame_overhead_s"] + totals["accept"] * est["verify_box_s"]
              + totals["delete"] * est["verify_box_s"] + totals["fix"] * est["fix_box_s"]
              + totals["add"] * est["draw_box_s"])
    res = {
        "reviewer": "scripted oracle using KITTI reference boxes (simulation, not a person)",
        "queued_frames_reviewed": len(q_ids),
        "actions": totals,
        "queued_frames_before": _prf(before_q, refs_q, classes),
        "queued_frames_after": _prf(after, refs_q, classes),
        "pool_before": _prf(pool_before, refs_pool, classes),
        "pool_after": _prf(pool_after, refs_pool, classes),
        "hours_saved_ESTIMATE": {
            "assumed_seconds": est,
            "formula": "manual = frames*frame_overhead + boxes*draw_box; "
                       "assisted = queued*frame_overhead + (accept+delete)*verify_box + fix*fix_box + add*draw_box",
            "manual_hours_estimate": round(manual_s / 3600, 3),
            "assisted_hours_estimate": round(hitl_s / 3600, 3),
            "saved_hours_estimate": round((manual_s - hitl_s) / 3600, 3),
            "note": "assumed per-action times, not measured; auto-label review outside the queue is assumed skipped",
        },
    }
    write_json(settings.results_dir / "autolabel" / "review_simulation.json", res)
    return res
