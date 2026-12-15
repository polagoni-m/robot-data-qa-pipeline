"""Write the tiny ONNX fixture and PyTorch reference outputs used by the C++ gtest and launch test.

The fixture is a randomly initialised 2-block DINOv2 detector (hidden size 32, input 28 x 56) with the
same input/output names, layouts and metadata as the real export, so CI needs no downloaded weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rdqa.vfm.dinodet import DinoDetector, ExportModel, postprocess, preprocess
from rdqa.vfm.export import export_detector

CLASSES = ["car", "pedestrian", "cyclist"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ros2/rdqa_vfm_detector/test/fixtures")
    args = ap.parse_args()
    from transformers import Dinov2Config, Dinov2Model

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    cfg = Dinov2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                       patch_size=14, image_size=28)
    det = DinoDetector(Dinov2Model(cfg), len(CLASSES)).eval()
    with torch.no_grad():  # centre logits near 0 so the fixture produces some detections at threshold 0.3
        det.head.bias[: len(CLASSES)] = 0.0
        det.head.weight.normal_(std=0.5)
    export_detector(det, out / "tiny_detector.onnx", (28, 56), classes=CLASSES)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (20, 50, 3), dtype=np.uint8)  # smaller than the input: padded, not resized
    img.tofile(out / "image_20x50.rgb")
    x, scale = preprocess(img, (28, 56))
    xf = x.astype(np.float32)[None] / 255.0
    xf.tofile(out / "input.bin")
    with torch.no_grad():
        heat, boxes = (t.numpy() for t in ExportModel(det)(torch.from_numpy(xf)))
    heat.astype(np.float32).tofile(out / "heat.bin")
    boxes.astype(np.float32).tofile(out / "boxes.bin")
    dets = postprocess(heat[0], boxes[0], CLASSES, 0.3, 0.5, 100, scale, (50, 20))
    with open(out / "dets.txt", "w") as f:
        for d in dets:
            f.write(f"{CLASSES.index(d['cls'])} {d['score']:.7f} " + " ".join(f"{v:.5f}" for v in d["box"]) + "\n")
    print(f"{len(dets)} detections, heat {heat.shape}, boxes {boxes.shape}")


if __name__ == "__main__":
    main()
