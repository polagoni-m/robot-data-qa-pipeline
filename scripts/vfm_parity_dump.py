"""Dump preprocessed eval frames and PyTorch (CPU, fp32) detector outputs for the C++ parity check.

python scripts/vfm_parity_dump.py --weights data/models/vfm/dinov2-lora-auto.pt --out data/parity/dinov2-lora-auto
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rdqa.config import get_settings, load_params
from rdqa.utils import read_json
from rdqa.vfm.data import image_path, load_rgb
from rdqa.vfm.dinodet import ExportModel, preprocess
from rdqa.vfm.train_det import load_detector


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=10)
    args = ap.parse_args()
    s, p = get_settings(), load_params()
    hw = tuple(p["vfm"]["det"]["input_hw"])
    ids = sorted(read_json(Path(s.data_dir) / "datasets" / "kitti_eval" / "eval_reference.json"))
    ids = ids[:: max(1, len(ids) // args.frames)][: args.frames]
    em = ExportModel(load_detector(args.weights, "cpu", merge=True)).eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(ids):
        x = preprocess(load_rgb(image_path(s.data_dir, f)), hw)[0].astype(np.float32)[None] / 255.0
        with torch.inference_mode():
            heat, boxes = (t.numpy() for t in em(torch.from_numpy(x)))
        x.tofile(out / f"input_{k}.bin")
        heat.tofile(out / f"heat_{k}.bin")
        boxes.tofile(out / f"boxes_{k}.bin")
    (out / "manifest.txt").write_text(f"{len(ids)} {hw[0]} {hw[1]} {heat.shape[1]} {heat.shape[2]} {heat.shape[3]}\n")
    (out / "frames.txt").write_text("\n".join(ids) + "\n")
    print(f"wrote {len(ids)} frames to {out}")


if __name__ == "__main__":
    main()
