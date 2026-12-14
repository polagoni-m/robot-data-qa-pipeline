"""Box matching, precision/recall/F1 and VOC-style AP@IoU, with KITTI-style ignore regions.

Conventions
- boxes are [x1, y1, x2, y2] in pixels
- a reference box flagged ``ignore`` (too small / too occluded / look-alike class) never counts as a
  miss, and a prediction matched to it is neither a true nor a false positive
- predictions shorter than ``min_height`` are dropped before matching (as KITTI does)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


@dataclass
class FrameMatch:
    tp: np.ndarray  # [P] bool, per prediction (sorted by score desc)
    fp: np.ndarray  # [P] bool
    scores: np.ndarray  # [P]
    n_gt: int  # non-ignored reference boxes
    missed: int  # non-ignored reference boxes left unmatched


def match_frame(
    pred_boxes, pred_scores, gt_boxes, gt_ignore, iou_thr: float = 0.5, min_height: float = 25.0
) -> FrameMatch:
    """Greedy matching by descending score, one class at a time (caller filters by class)."""
    pb = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    ps = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
    keep = (pb[:, 3] - pb[:, 1]) >= min_height
    pb, ps = pb[keep], ps[keep]
    order = np.argsort(-ps, kind="stable")
    pb, ps = pb[order], ps[order]
    gb = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    gi = np.asarray(gt_ignore, dtype=bool).reshape(-1)
    ious = iou_matrix(pb, gb)
    used = np.zeros(len(gb), dtype=bool)
    tp = np.zeros(len(pb), dtype=bool)
    fp = np.zeros(len(pb), dtype=bool)
    for i in range(len(pb)):
        best, best_j = iou_thr, -1
        # prefer an unmatched non-ignored box
        for j in range(len(gb)):
            if not used[j] and not gi[j] and ious[i, j] >= best:
                best, best_j = ious[i, j], j
        if best_j >= 0:
            used[best_j] = True
            tp[i] = True
            continue
        # otherwise, overlapping an ignore region -> discard silently
        if len(gb) and np.any(gi & (ious[i] >= iou_thr)):
            continue
        fp[i] = True
    n_gt = int((~gi).sum())
    missed = int((~gi & ~used).sum())
    # drop predictions that were discarded (neither tp nor fp)
    kept = tp | fp
    return FrameMatch(tp[kept], fp[kept], ps[kept], n_gt, missed)


def voc_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    """All-point interpolated average precision (PASCAL VOC 2010+)."""
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def accumulate(matches: list[FrameMatch]) -> dict:
    """Pool per-frame matches of one class into a PR curve and AP."""
    n_gt = sum(m.n_gt for m in matches)
    if not matches:
        return {"ap": 0.0, "n_gt": 0, "n_pred": 0}
    scores = np.concatenate([m.scores for m in matches]) if matches else np.zeros(0)
    tp = np.concatenate([m.tp for m in matches]).astype(np.float64)
    fp = np.concatenate([m.fp for m in matches]).astype(np.float64)
    order = np.argsort(-scores, kind="stable")
    tp, fp, scores = tp[order], fp[order], scores[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    rec = ctp / max(n_gt, 1)
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    ap = voc_ap(rec, prec) if n_gt > 0 else float("nan")
    return {"ap": ap, "n_gt": n_gt, "n_pred": int(len(scores)), "recall": rec, "precision": prec, "scores": scores}


def prf_at(matches: list[FrameMatch], thr: float) -> dict:
    """Precision / recall / F1 when keeping predictions with score >= thr."""
    tp = sum(int((m.tp & (m.scores >= thr)).sum()) for m in matches)
    fp = sum(int((m.fp & (m.scores >= thr)).sum()) for m in matches)
    n_gt = sum(m.n_gt for m in matches)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt if n_gt else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"threshold": thr, "tp": tp, "fp": fp, "fn": n_gt - tp, "n_gt": n_gt,
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def evaluate_detections(preds: dict, refs: dict, classes: list[str], iou_thr: float = 0.5,
                        min_height: float = 25.0) -> dict[str, list[FrameMatch]]:
    """preds: {frame_id: [{"cls","box","score"}]}, refs: {frame_id: [{"cls","box","ignore"}]}.

    Returns per-class lists of FrameMatch. Look-alike reference boxes (e.g. van for car) have
    ``cls`` set to the class they resemble and ``ignore`` True.
    """
    out: dict[str, list[FrameMatch]] = {c: [] for c in classes}
    for fid, rb in refs.items():
        pr = preds.get(fid, [])
        for c in classes:
            p = [d for d in pr if d["cls"] == c]
            g = [b for b in rb if b["cls"] == c]
            out[c].append(match_frame([d["box"] for d in p], [d["score"] for d in p],
                                      [b["box"] for b in g], [b["ignore"] for b in g], iou_thr, min_height))
    return out


def map_summary(per_class: dict[str, list[FrameMatch]]) -> dict:
    aps = {}
    for c, ms in per_class.items():
        acc = accumulate(ms)
        aps[c] = {"ap50": None if np.isnan(acc["ap"]) else round(acc["ap"], 4), "n_gt": acc["n_gt"],
                  "n_pred": acc["n_pred"]}
    valid = [v["ap50"] for v in aps.values() if v["ap50"] is not None]
    return {"map50": round(float(np.mean(valid)), 4) if valid else 0.0, "per_class": aps}
