"""Drive-disjoint splits, images and box labels for the VFM experiments.

Splits reuse the P12 drive split (params.yaml ``kitti``) and nothing else:
- train: train_pool frames of the train drives except the validation drive
- val:   train_pool frames of ``dataset.val_drive`` (the drive P12 already uses for training-time validation)
- test:  the 119 frames of the 2 eval drives, the same frames P12's gate evaluates on

``assert_drive_disjoint`` fails loudly if any drive appears in more than one split.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import read_json


def drive_of(fid: str) -> str:
    return fid.split("/")[0]


def assert_drive_disjoint(splits: dict[str, list[str]]) -> dict[str, list[str]]:
    drives = {k: sorted({drive_of(f) for f in v}) for k, v in splits.items()}
    names = list(drives)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            common = set(drives[a]) & set(drives[b])
            if common:
                raise ValueError(f"splits {a} and {b} share drives {sorted(common)}")
    return drives


def make_splits(ref: dict, val_drive: str) -> dict[str, list[str]]:
    """ref = data/reference/kitti_ref_boxes.json ({fid: {"split", "boxes"}})."""
    train = sorted(k for k, r in ref.items() if r["split"] == "train_pool" and drive_of(k) != val_drive)
    val = sorted(k for k, r in ref.items() if r["split"] == "train_pool" and drive_of(k) == val_drive)
    test = sorted(k for k, r in ref.items() if r["split"] == "eval")
    splits = {"train": train, "val": val, "test": test}
    assert_drive_disjoint(splits)
    return splits


def image_path(data_dir: Path, fid: str) -> Path:
    """JPEGs written by P12's dataset stage (the same files YOLO trained and was evaluated on)."""
    name = fid.replace("/", "__") + ".jpg"
    for p in (Path(data_dir) / "datasets" / "kitti_eval" / "images" / "eval" / name,
              Path(data_dir) / "datasets" / "kitti_auto" / "images" / "train" / name,
              Path(data_dir) / "datasets" / "kitti_auto" / "images" / "val" / name):
        if p.exists():
            return p
    raise FileNotFoundError(name)


def load_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def auto_labels(autolabels: dict, thresholds: dict, keep: float, fids: list[str]) -> dict[str, list[dict]]:
    """P12's ``auto`` label set: Grounding DINO + SlimSAM labels at or above the per-class keep score."""
    out = {}
    for f in fids:
        out[f] = [{"cls": d["cls"], "box": list(d["box"]), "ignore": False}
                  for d in autolabels.get(f, []) if d["score"] >= thresholds.get(d["cls"], keep)]
    return out


def reference_labels(ref: dict, fids: list[str]) -> dict[str, list[dict]]:
    """KITTI projected 3D-tracklet boxes with P12's ignore flags (Misc boxes, class None, are dropped)."""
    return {f: [b for b in ref[f]["boxes"] if b["cls"] is not None] for f in fids}


def load_label_set(data_dir: Path, params: dict, label_set: str, fids: list[str]) -> dict[str, list[dict]]:
    data_dir = Path(data_dir)
    if label_set == "auto":
        thr_path = data_dir / "autolabels" / "class_thresholds.json"
        thr = read_json(thr_path) if params["autolabel"].get("per_class_threshold") and thr_path.exists() else {}
        return auto_labels(read_json(data_dir / "autolabels" / "autolabels.json"), thr,
                           params["autolabel"]["keep_score"], fids)
    if label_set == "reference":
        return reference_labels(read_json(data_dir / "reference" / "kitti_ref_boxes.json"), fids)
    raise ValueError(label_set)
