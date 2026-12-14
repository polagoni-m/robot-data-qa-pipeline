"""Stage 3a: build versioned train/eval datasets (YOLO layout) with a lineage manifest.

- train set: train_pool frames with auto-labels (score >= keep_score); a drive-disjoint slice of it is
  used as the training-time validation set (also auto-labelled)
- eval set: eval-drive frames with the KITTI reference boxes (never used for training)
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil

from PIL import Image
from sqlalchemy import select

from .catalog import Asset, Label, session_factory
from .storage import get_store
from .utils import read_json, write_json


def yolo_line(cls_idx: int, box: list[float], w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    x1, x2 = max(0.0, x1), min(float(w), x2)
    y1, y2 = max(0.0, y1), min(float(h), y2)
    return f"{cls_idx} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def _labels_reviewed(settings, keep: float, thr: dict | None = None) -> dict[str, list[dict]]:
    """Auto-labels with review decisions applied (deleted removed, fixed/added included)."""
    Session = session_factory(settings.db_url)
    out: dict[str, list[dict]] = {}
    with Session() as s:
        for lb, a in s.execute(select(Label, Asset).join(Asset, Asset.id == Label.asset_id)
                               .where(Asset.split == "train_pool", Asset.variant == "clean")):
            if lb.status == "deleted":
                continue
            if lb.status == "auto" and (lb.score or 0) < (thr or {}).get(lb.cls, keep):
                continue
            out.setdefault(a.uid, []).append({"cls": lb.cls, "box": lb.box(), "score": lb.score or 1.0})
    return out


def build(settings, params: dict, label_set: str = "auto") -> dict:
    classes = params["classes"]
    keep = params["autolabel"]["keep_score"]
    store = get_store(settings)
    ref = read_json(settings.data_dir / "reference" / "kitti_ref_boxes.json")
    thr_path = settings.data_dir / "autolabels" / "class_thresholds.json"
    thr = read_json(thr_path) if params["autolabel"].get("per_class_threshold") and thr_path.exists() else {}
    if label_set == "auto":
        labels = {k: [d for d in v if d["score"] >= thr.get(d["cls"], keep)]
                  for k, v in read_json(settings.data_dir / "autolabels" / "autolabels.json").items()}
    elif label_set == "eval":
        labels = {}
    elif label_set == "reviewed":
        labels = _labels_reviewed(settings, keep, thr)
        for k in read_json(settings.data_dir / "autolabels" / "autolabels.json"):
            labels.setdefault(k, [])
    else:
        raise ValueError(label_set)
    root = settings.data_dir / "datasets" / f"kitti_{label_set}"
    if root.exists():
        shutil.rmtree(root)
    train_ids = sorted(labels)
    drives = sorted({k.split("/")[0] for k in train_ids})
    val_drive = params["dataset"]["val_drive"] if params["dataset"]["val_drive"] in drives else (drives or [""])[-1]
    eval_ids = sorted(k for k, v in ref.items() if v["split"] == "eval")
    Session = session_factory(settings.db_url)
    with Session() as s:
        keys = {a.uid: a for a in s.scalars(select(Asset).where(Asset.kind == "kitti_frame", Asset.variant == "clean"))}
    manifest = {"label_set": label_set, "keep_score": keep, "class_keep_score": thr, "classes": classes, "files": {}}

    def put(fid: str, sub: str, boxes: list[dict] | None):
        a = keys[fid]
        img = Image.open(io.BytesIO(store.get(a.meta["key"]))).convert("RGB")
        name = fid.replace("/", "__")
        ip = root / "images" / sub / f"{name}.jpg"
        ip.parent.mkdir(parents=True, exist_ok=True)
        img.save(ip, quality=92)
        rec = {"source": a.uri, "source_sha256": a.sha256, "split": sub}
        if boxes is not None:
            lp = root / "labels" / sub / f"{name}.txt"
            lp.parent.mkdir(parents=True, exist_ok=True)
            lines = [yolo_line(classes.index(d["cls"]), d["box"], img.width, img.height) for d in boxes]
            lp.write_text("\n".join(lines) + ("\n" if lines else ""))
            rec["n_boxes"] = len(lines)
        manifest["files"][fid] = rec

    if label_set == "eval":
        for fid in eval_ids:
            put(fid, "eval", None)  # eval boxes stay in the reference file (with ignore flags)
        write_json(root / "eval_reference.json", {k: ref[k]["boxes"] for k in eval_ids})
        manifest["counts"] = {"eval": len(eval_ids)}
        blob = json.dumps(manifest, sort_keys=True).encode()
        manifest["manifest_sha256"] = hashlib.sha256(blob).hexdigest()
        write_json(root / "manifest.json", manifest)
        return {"label_set": "eval", "counts": manifest["counts"], "manifest_sha256": manifest["manifest_sha256"]}
    val_ids = {f for f in train_ids if f.startswith(val_drive)}
    if not val_ids or len(val_ids) == len(train_ids):  # tiny subsets: fall back to every 7th frame
        val_ids = set(train_ids[::7])
        val_drive = "every 7th frame"
    for fid in train_ids:
        put(fid, "val" if fid in val_ids else "train", labels[fid])
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes))
    )
    manifest["counts"] = {sub: sum(1 for r in manifest["files"].values() if r["split"] == sub)
                          for sub in ("train", "val")}
    manifest["boxes"] = {sub: sum(r.get("n_boxes", 0) for r in manifest["files"].values() if r["split"] == sub)
                         for sub in ("train", "val")}
    manifest["val_drive"] = val_drive
    blob = json.dumps(manifest, sort_keys=True).encode()
    manifest["manifest_sha256"] = hashlib.sha256(blob).hexdigest()
    write_json(root / "manifest.json", manifest)
    return {k: manifest[k] for k in ("label_set", "counts", "boxes", "val_drive", "manifest_sha256")}


def run(settings, params: dict) -> dict:
    out = {ls: build(settings, params, ls) for ls in ["eval", *params["dataset"]["label_sets"]]}
    write_json(settings.results_dir / "dataset" / "datasets.json", out)
    return out
