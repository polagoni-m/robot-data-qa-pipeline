"""mAP@0.5 of a detector on the KITTI eval split (reference boxes with ignore regions)."""

from __future__ import annotations

from pathlib import Path

from .metrics import evaluate_detections, map_summary
from .utils import read_json


def predict_dir(detector, image_dir: Path, batch: int = 8) -> dict[str, list[dict]]:
    paths = sorted(Path(image_dir).glob("*.jpg"))
    preds = {}
    for i in range(0, len(paths), batch):
        chunk = paths[i : i + batch]
        for p, dets in zip(chunk, detector([str(x) for x in chunk])):
            preds[p.stem.replace("__", "/")] = dets
    return preds


def evaluate(detector, eval_root: Path, classes: list[str]) -> dict:
    refs = read_json(Path(eval_root) / "eval_reference.json")
    preds = predict_dir(detector, Path(eval_root) / "images" / "eval")
    res = map_summary(evaluate_detections(preds, refs, classes))
    res["frames"] = len(refs)
    return res
