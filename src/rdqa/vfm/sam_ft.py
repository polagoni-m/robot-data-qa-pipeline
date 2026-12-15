"""Fine-tune SAM's mask decoder only (SlimSAM, image encoder and prompt encoder frozen).

Train frames: the review queue of P12's hard-sample miner (results/autolabel/mining.json), val: the
val drive, test: P12's eval frames; all drive-disjoint. Targets: LiDAR-derived reference masks
(``refmask``). Prompts: one box per object, either the projected-cuboid box P12 uses as its reference
box ("cuboid") or the bounding box of the reference mask ("tight"); training mixes both with jitter.
Image embeddings are computed once with the frozen encoder, so training only runs the decoder.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..utils import log, machine_info, read_json, write_json
from .data import assert_drive_disjoint, drive_of, load_rgb
from .refmask import KittiMaskSource
from .train_det import seed_all

LONGEST = 1024


def preprocess_shape(h: int, w: int, longest: int = LONGEST) -> tuple[int, int]:
    s = longest / max(h, w)
    return int(h * s + 0.5), int(w * s + 0.5)


def scale_boxes(boxes: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Original-pixel boxes -> coordinates of the 1024-longest-side resized image (as SamProcessor does)."""
    h, w = hw
    nh, nw = preprocess_shape(h, w)
    b = np.asarray(boxes, np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] *= nw / w
    b[:, [1, 3]] *= nh / h
    return b.astype(np.float32)


def upscale_logits(low: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """[N, 1, 256, 256] decoder logits -> [N, H, W] logits at the original resolution (differentiable)."""
    h, w = hw
    nh, nw = preprocess_shape(h, w)
    x = F.interpolate(low, (LONGEST, LONGEST), mode="bilinear", align_corners=False)[..., :nh, :nw]
    return F.interpolate(x, (h, w), mode="bilinear", align_corners=False)[:, 0]


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / union) if union else 0.0


def jitter(box: list[float], frac: float, rng: np.random.Generator, hw: tuple[int, int]) -> list[float]:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    d = rng.uniform(-frac, frac, 4) * np.array([bw, bh, bw, bh])
    b = [x1 + d[0], y1 + d[1], x2 + d[2], y2 + d[3]]
    b = [min(max(b[0], 0), hw[1] - 1), min(max(b[1], 0), hw[0] - 1), min(max(b[2], 0), hw[1]), min(max(b[3], 0), hw[0])]
    if b[2] - b[0] < 2 or b[3] - b[1] < 2:
        return list(box)
    return b


def sam_splits(results_dir: Path, ref: dict, val_drive: str) -> dict[str, list[str]]:
    queue = sorted(q["uid"] for q in read_json(Path(results_dir) / "autolabel" / "mining.json")["queue"])
    splits = {"train": [f for f in queue if drive_of(f) != val_drive],
              "val": sorted(k for k, r in ref.items() if r["split"] == "train_pool" and drive_of(k) == val_drive),
              "test": sorted(k for k, r in ref.items() if r["split"] == "eval")}
    assert_drive_disjoint(splits)
    return splits


def load_sam(name: str, device: str):
    from transformers import SamModel, SamProcessor

    model = SamModel.from_pretrained(name, use_kernels=False).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, SamProcessor.from_pretrained(name)


@torch.no_grad()
def embed_frames(model, processor, src: KittiMaskSource, fids: list[str], device: str) -> dict:
    out = {}
    for f in fids:
        img = load_rgb(src.image_path(f))
        hw = img.shape[:2]
        px = processor(images=img, return_tensors="pt")["pixel_values"].to(device)
        emb = model.get_image_embeddings(px)
        objs = src.objects(f, hw)
        out[f] = {"emb": emb.cpu(), "hw": hw, "objs": objs}
    return out


def decode(model, emb: torch.Tensor, boxes: np.ndarray, hw, device: str):
    b = torch.from_numpy(scale_boxes(boxes, hw))[None].to(device)
    o = model(image_embeddings=emb.to(device), input_boxes=b, multimask_output=False)
    return o.pred_masks[0], o.iou_scores[0, :, 0]  # [N, 1, 256, 256], [N]


@torch.no_grad()
def evaluate(model, frames: dict, device: str, prompts=("tight", "cuboid")) -> dict:
    model.eval()
    res = {}
    for pr in prompts:
        ious, per_cls = [], {}
        for f in sorted(frames):
            fr = frames[f]
            if not fr["objs"]:
                continue
            boxes = np.array([o.tight_box if pr == "tight" else o.cuboid_box for o in fr["objs"]])
            low, _ = decode(model, fr["emb"], boxes, fr["hw"], device)
            pred = (upscale_logits(low, fr["hw"]) > 0).cpu().numpy()
            for o, pm in zip(fr["objs"], pred):
                v = mask_iou(pm, o.mask)
                ious.append(v)
                per_cls.setdefault(o.cls, []).append(v)
        a = np.array(ious)
        res[pr] = {"objects": len(a), "mean_iou": round(float(a.mean()), 4),
                   "median_iou": round(float(np.median(a)), 4),
                   "share_iou_ge_0.5": round(float((a >= 0.5).mean()), 4),
                   "share_iou_ge_0.75": round(float((a >= 0.75).mean()), 4),
                   "per_class": {c: {"objects": len(v), "mean_iou": round(float(np.mean(v)), 4)}
                                 for c, v in sorted(per_cls.items())}}
    return res


def seg_loss(logits: torch.Tensor, gt: torch.Tensor, iou_pred: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """SAM's recipe: 20 x focal + dice on the mask, MSE between predicted and actual IoU."""
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, gt, reduction="none")
    pt = p * gt + (1 - p) * (1 - gt)
    focal = (0.25 * gt + 0.75 * (1 - gt)) * (1 - pt) ** 2 * ce
    focal = focal.flatten(1).mean(1)
    inter = (p * gt).flatten(1).sum(1)
    dice = 1 - (2 * inter + 1) / (p.flatten(1).sum(1) + gt.flatten(1).sum(1) + 1)
    with torch.no_grad():
        hard = (logits > 0).float()
        i = (hard * gt).flatten(1).sum(1)
        u = ((hard + gt) > 0).float().flatten(1).sum(1)
        actual = i / u.clamp(min=1)
    iou_l = F.mse_loss(iou_pred.float(), actual)
    loss = (20 * focal + dice).mean() + iou_l
    parts = {"focal": float(focal.detach().mean()), "dice": float(dice.detach().mean()),
             "iou_mse": float(iou_l.detach())}
    return loss, parts


def ref_summary(frames: dict) -> dict:
    objs = [o for fr in frames.values() for o in fr["objs"]]
    fill = [o.mask.sum() / max((o.tight_box[2] - o.tight_box[0]) * (o.tight_box[3] - o.tight_box[1]), 1) for o in objs]
    cub = [o.mask.sum() / max((o.cuboid_box[2] - o.cuboid_box[0]) * (o.cuboid_box[3] - o.cuboid_box[1]), 1)
           for o in objs]
    return {"frames": len(frames), "objects": len(objs),
            "per_class": {c: sum(1 for o in objs if o.cls == c) for c in sorted({o.cls for o in objs})},
            "lidar_points_median": int(np.median([o.n_points for o in objs])) if objs else 0,
            "mask_area_over_tight_box_mean": round(float(np.mean(fill)), 3) if objs else None,
            "mask_area_over_cuboid_box_mean": round(float(np.mean(cub)), 3) if objs else None}


def run(settings, params: dict, device: str = "cuda") -> dict:
    import mlflow

    from .tracking import setup

    cfg = params["vfm"]["sam"]
    seed_all(params["seed"])
    rng = np.random.default_rng(params["seed"])
    data = Path(settings.data_dir)
    ref = read_json(data / "reference" / "kitti_ref_boxes.json")
    splits = sam_splits(settings.results_dir, ref, params["dataset"]["val_drive"])
    src = KittiMaskSource(settings.kitti_root, params["kitti"]["ref"], cfg["ground_margin_m"], cfg["min_points"])
    model, processor = load_sam(cfg["model"], device)
    t0 = time.perf_counter()
    frames = {k: embed_frames(model, processor, src, v, device) for k, v in splits.items()}
    embed_s = time.perf_counter() - t0
    refs = {k: ref_summary(v) for k, v in frames.items()}
    log.info("reference masks: %s", refs)
    before = {k: evaluate(model, frames[k], device) for k in ("val", "test")}
    log.info("zero-shot: val %s test %s", before["val"]["tight"]["mean_iou"], before["test"]["tight"]["mean_iou"])

    dec = model.mask_decoder
    for p in dec.parameters():
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in dec.parameters())
    n_total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(dec.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    primary = cfg["primary_prompt"]
    best, best_state, best_epoch, history = before["val"][primary]["mean_iou"], None, 0, []
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in dec.state_dict().items()})
    setup(settings, params["vfm"]["experiment"])
    with mlflow.start_run(run_name="slimsam-decoder-ft") as run:
        mlflow.log_params({"model": cfg["model"], "trainable": "mask_decoder", "trainable_params": n_train,
                           "total_params": n_total, "epochs": cfg["epochs"], "lr": cfg["lr"],
                           "box_jitter": cfg["box_jitter"], "train_frames": cfg["train_frames"],
                           "reference": "LiDAR-in-3D-box convex hull"})
        mlflow.log_metric("val_mean_iou", best, step=0)
        t1 = time.perf_counter()
        train_ids = [f for f in sorted(frames["train"]) if frames["train"][f]["objs"]]
        for ep in range(cfg["epochs"]):
            model.train()
            order = rng.permutation(len(train_ids))
            losses = []
            for i in order:
                fr = frames["train"][train_ids[i]]
                boxes = np.array([jitter(o.tight_box if rng.random() < 0.5 else o.cuboid_box, cfg["box_jitter"], rng,
                                         fr["hw"]) for o in fr["objs"]])
                gt = torch.from_numpy(np.stack([o.mask for o in fr["objs"]])).float().to(device)
                low, iou_pred = decode(model, fr["emb"], boxes, fr["hw"], device)
                loss, parts = seg_loss(upscale_logits(low, fr["hw"]), gt, iou_pred)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
            v = evaluate(model, frames["val"], device, prompts=(primary,))[primary]["mean_iou"]
            row = {"epoch": ep + 1, "loss": round(float(np.mean(losses)), 4), "val_mean_iou": v}
            history.append(row)
            mlflow.log_metric("train_loss", row["loss"], step=ep + 1)
            mlflow.log_metric("val_mean_iou", v, step=ep + 1)
            log.info("sam epoch %s", row)
            if v > best:
                best, best_epoch = v, ep + 1
                best_state = copy.deepcopy({k: x.detach().cpu() for k, x in dec.state_dict().items()})
        train_s = time.perf_counter() - t1
        dec.load_state_dict(best_state)
        after = {k: evaluate(model, frames[k], device) for k in ("val", "test")}
        for pr in ("tight", "cuboid"):
            mlflow.log_metric(f"eval_mean_iou_{pr}", after["test"][pr]["mean_iou"])
            mlflow.log_metric(f"baseline_eval_mean_iou_{pr}", before["test"][pr]["mean_iou"])
        out_dir = data / "models" / "vfm"
        out_dir.mkdir(parents=True, exist_ok=True)
        wpath = out_dir / "slimsam-decoder-ft.pt"
        torch.save({"model": cfg["model"], "mask_decoder": best_state}, wpath)
        mlflow.log_artifact(str(wpath), artifact_path="weights")
        summary = {"model": cfg["model"], "trained": "mask_decoder only (image encoder and prompt encoder frozen)",
                   "params": {"trainable": n_train, "total": n_total},
                   "reference": "convex hull of LiDAR returns inside each annotated 3D box, projected to camera 2, "
                                "minus nearer objects (src/rdqa/vfm/refmask.py)",
                   "frames": {k: len(v) for k, v in splits.items()},
                   "drives": {k: sorted({drive_of(f) for f in v}) for k, v in splits.items()},
                   "reference_masks": refs, "primary_prompt": primary,
                   "embed_seconds": round(embed_s, 1), "train_seconds": round(train_s, 1),
                   "best_epoch": best_epoch, "history": history,
                   "zero_shot": before, "fine_tuned": after, "weights": str(wpath),
                   "mlflow_run_id": run.info.run_id, "machine": machine_info()}
    write_json(settings.results_dir / "vfm" / "sam" / "sam_decoder_ft.json", summary)
    log.info("sam test %s: %.4f -> %.4f", primary, before["test"][primary]["mean_iou"],
             after["test"][primary]["mean_iou"])
    return summary
