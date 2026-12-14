"""Stage 2c: hard-sample mining into the review queue.

Per-frame priority = uncertain labels (score in the uncertain band)
                   + loose labels (SAM mask fills little of the box)
                   + disagreements with an independent detector (COCO YOLO, zero-shot)
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image
from sqlalchemy import delete

from .catalog import ReviewItem, assets_by_split, session_factory
from .metrics import iou_matrix
from .storage import get_store
from .utils import read_json, write_json


def frame_signals(labels: list[dict], other: list[dict], cfg: dict, keep_score: float,
                  min_height: float = 25.0) -> dict:
    lo, hi = cfg["uncertain_low"], cfg["uncertain_high"]
    uncertain = sum(lo <= d["score"] < hi for d in labels)
    kept = [d for d in labels if d["score"] >= keep_score]
    loose = sum(d.get("mask_fill", 1.0) < cfg["min_mask_fill"] for d in kept)
    a = [d for d in kept if d["box"][3] - d["box"][1] >= min_height]
    b = [d for d in other if d["score"] >= 0.4 and d["box"][3] - d["box"][1] >= min_height]
    disagree = 0
    for c in {d["cls"] for d in a + b}:
        ac = np.array([d["box"] for d in a if d["cls"] == c]).reshape(-1, 4)
        bc = np.array([d["box"] for d in b if d["cls"] == c]).reshape(-1, 4)
        m = iou_matrix(ac, bc)
        disagree += int((m.max(axis=1) < 0.5).sum() if len(bc) else len(ac))
        disagree += int((m.max(axis=0) < 0.5).sum() if len(ac) else len(bc))
    return {"uncertain": int(uncertain), "loose": int(loose), "disagree": int(disagree),
            "priority": float(uncertain + loose + disagree)}


def frame_errors(labels: list[dict], ref: list[dict], keep_score: float, classes: list[str]) -> int:
    from .metrics import match_frame

    err = 0
    for c in classes:
        p = [d for d in labels if d["cls"] == c and d["score"] >= keep_score]
        g = [r for r in ref if r["cls"] == c]
        m = match_frame([d["box"] for d in p], [d["score"] for d in p], [r["box"] for r in g],
                        [r["ignore"] for r in g])
        err += int(m.fp.sum()) + m.missed
    return err


def run(settings, params: dict, device: str | None = None) -> dict:
    from .detector import YoloDetector
    from .fetch_models import yolo_weights

    cfg = params["mining"]
    keep = params["autolabel"]["keep_score"]
    labels = read_json(settings.data_dir / "autolabels" / "autolabels.json")
    ref_all = read_json(settings.data_dir / "reference" / "kitti_ref_boxes.json")
    store = get_store(settings)
    Session = session_factory(settings.db_url)
    det = YoloDetector(str(yolo_weights(params)), device=device or settings.device, imgsz=params["train"]["imgsz"])
    rows = []
    with Session() as s:
        assets = [a for a in assets_by_split(s, "train_pool") if a.uid in labels]
        for i in range(0, len(assets), 8):
            chunk = assets[i : i + 8]
            imgs = [Image.open(io.BytesIO(store.get(a.meta["key"]))).convert("RGB") for a in chunk]
            others = det(imgs)
            for a, o in zip(chunk, others):
                sig = frame_signals(labels[a.uid], o, cfg, keep)
                rows.append({"asset_id": a.id, "uid": a.uid, **sig})
        rows.sort(key=lambda r: -r["priority"])
        n_queue = max(1, int(round(cfg["queue_fraction"] * len(rows))))
        queued = rows[:n_queue]
        s.execute(delete(ReviewItem))
        for r in queued:
            s.add(ReviewItem(asset_id=r["asset_id"], priority=r["priority"],
                             reasons={k: r[k] for k in ("uncertain", "loose", "disagree")}, status="pending"))
        s.commit()
    # how well does the priority find frames whose auto-labels are wrong? (measured with the reference)
    for r in rows:
        r["errors"] = frame_errors(labels[r["uid"]], ref_all[r["uid"]]["boxes"], keep, params["classes"])
    q_ids = {r["uid"] for r in queued}
    q_err = [r["errors"] for r in rows if r["uid"] in q_ids]
    n_err = [r["errors"] for r in rows if r["uid"] not in q_ids]
    rng = np.random.default_rng(params["seed"])
    rand_err = [float(np.mean(rng.choice([r["errors"] for r in rows], size=len(queued), replace=False)))
                for _ in range(1000)]
    total_err = sum(r["errors"] for r in rows)
    res = {
        "pool_frames": len(rows),
        "queued_frames": len(queued),
        "queue_fraction": cfg["queue_fraction"],
        "mean_errors_per_frame_queued": round(float(np.mean(q_err)), 3),
        "mean_errors_per_frame_not_queued": round(float(np.mean(n_err)), 3) if n_err else None,
        "mean_errors_per_frame_random_queue_same_size": round(float(np.mean(rand_err)), 3),
        "share_of_all_label_errors_in_queue": round(sum(q_err) / max(total_err, 1), 4),
        "frames_with_any_error_queued": round(float(np.mean([e > 0 for e in q_err])), 4),
        "frames_with_any_error_pool": round(float(np.mean([r["errors"] > 0 for r in rows])), 4),
        "error_definition": "false-positive auto-labels + missed reference boxes at keep_score, IoU 0.5",
        "spearman_priority_vs_errors": round(float(_spearman([r["priority"] for r in rows],
                                                             [r["errors"] for r in rows])), 4),
        "queue": [{k: r[k] for k in ("uid", "priority", "uncertain", "loose", "disagree", "errors")} for r in queued],
    }
    write_json(settings.results_dir / "autolabel" / "mining.json", res)
    return res


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr

    return spearmanr(a, b).statistic
