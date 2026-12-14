"""CPU-only gate smoke test for CI (no external services, no KITTI data).

Builds a small synthetic detection set (drawn boxes on textured backgrounds), fine-tunes YOLOv8n for a
few epochs on CPU, evaluates candidate vs the COCO zero-shot baseline with the project's evaluator,
applies the promotion rule, exports to ONNX and checks ONNX Runtime parity. Exits 1 if the candidate is
not promoted. It exercises the gate mechanics; the numbers say nothing about KITTI performance.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rdqa.config import load_params
from rdqa.detector import YoloDetector
from rdqa.fetch_models import yolo_weights
from rdqa.gate import decide, export_onnx, parity
from rdqa.metrics import evaluate_detections, map_summary
from rdqa.train import _quiet_ultralytics
from rdqa.utils import write_json

CLASSES = ["car", "pedestrian", "cyclist"]


def synth(root: Path, n: int, seed: int, w: int = 416, h: int = 128) -> dict:
    rng = np.random.default_rng(seed)
    refs = {}
    for split, count in (("train", n), ("val", n // 4), ("eval", n // 2)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            bg = (rng.random((h, w, 3)) * 60 + np.linspace(60, 160, w)[None, :, None]).astype(np.uint8)
            im = Image.fromarray(bg)
            d = ImageDraw.Draw(im)
            boxes, lines = [], []
            for _ in range(rng.integers(1, 4)):
                c = int(rng.integers(0, 3))
                bw, bh = {0: (60, 32), 1: (16, 44), 2: (34, 44)}[c]
                bw, bh = int(bw * rng.uniform(0.8, 1.3)), int(bh * rng.uniform(0.8, 1.3))
                x1, y1 = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
                col = tuple(int(v) for v in rng.integers(0, 255, 3))
                if c == 2:
                    d.ellipse([x1, y1 + bh // 2, x1 + bw, y1 + bh], outline=col, width=3)
                    d.rectangle([x1 + bw // 3, y1, x1 + 2 * bw // 3, y1 + bh // 2], fill=col)
                else:
                    d.rectangle([x1, y1, x1 + bw, y1 + bh], fill=col)
                boxes.append({"cls": CLASSES[c], "box": [x1, y1, x1 + bw, y1 + bh], "ignore": False})
                lines.append(f"{c} {(x1 + bw / 2) / w:.6f} {(y1 + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
            name = f"{split}{i:04d}"
            im.save(root / "images" / split / f"{name}.jpg", quality=95)
            (root / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")
            if split == "eval":
                refs[name] = boxes
    (root / "data.yaml").write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n"
                                    + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    return refs


def evaluate(det, root: Path, refs: dict) -> float:
    paths = sorted((root / "images" / "eval").glob("*.jpg"))
    preds = {}
    for k in range(0, len(paths), 8):
        chunk = paths[k : k + 8]
        for p, dets in zip(chunk, det([str(x) for x in chunk])):
            preds[p.stem] = dets
    return map_summary(evaluate_detections(preds, refs, CLASSES, min_height=10))["map50"]


def main() -> int:
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="runs/ci_smoke")
    ap.add_argument("--out", default="results/ci/gate_smoke.json")
    ap.add_argument("--images", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=15)
    a = ap.parse_args()
    _quiet_ultralytics()
    params = load_params()
    root = Path(a.workdir).resolve()
    refs = synth(root / "data", a.images, params["seed"])
    w0 = str(yolo_weights(params))
    t0 = time.perf_counter()
    YOLO(w0).train(data=str(root / "data" / "data.yaml"), epochs=a.epochs, imgsz=416, batch=8, workers=0,
                   device="cpu", project=str(root), name="train", exist_ok=True, amp=False, plots=False,
                   seed=params["seed"], deterministic=True, verbose=False)
    train_s = time.perf_counter() - t0
    cand_w = str(root / "train" / "weights" / "best.pt")
    base = evaluate(YoloDetector(w0, "cpu", 416, 0.05), root / "data", refs)
    cand = evaluate(YoloDetector(cand_w, "cpu", 416, 0.05), root / "data", refs)
    dec = decide(base, cand, params["gate"]["min_improvement"])
    out = {"note": "synthetic CPU smoke test of the gate mechanics (not a KITTI result)",
           "baseline_map50": base, "candidate_map50": cand, "train_seconds": round(train_s, 1), "metric_gate": dec}
    if dec["metric_ok"]:
        onnx_path = export_onnx(cand_w, 416)
        imgs = sorted((root / "data" / "images" / "eval").glob("*.jpg"))[:5]
        par = parity(cand_w, onnx_path, imgs, 416, params["gate"]["onnx_atol"], params["gate"]["onnx_rtol"])
        dec = decide(base, cand, params["gate"]["min_improvement"], par["pass"])
        out["parity"] = par
    out["final"] = dec
    out["decision"] = "PROMOTED" if dec["promote"] else "REJECTED"
    write_json(a.out, out)
    print(json.dumps(out, indent=1))
    return 0 if dec["promote"] else 1


if __name__ == "__main__":
    sys.exit(main())
