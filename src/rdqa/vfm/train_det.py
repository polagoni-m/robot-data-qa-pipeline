"""Train the DINOv2 detector head as a linear probe (frozen backbone) or with LoRA adapters.

Both methods share the head, targets, loss, augmentation (horizontal flip), seed, selection rule
(best val mAP@0.5 against the val drive's labels of the same label set) and test evaluation (P12's
eval frames and AP@0.5 evaluator with ignore regions).
"""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..metrics import evaluate_detections, map_summary
from ..utils import log, machine_info, read_json, write_json
from .data import image_path, load_label_set, load_rgb, make_splits
from .dinodet import DinoDetector, build_backbone, decode_outputs, det_loss, encode_targets, postprocess, preprocess
from .lora import count_params, inject_lora


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _stack_targets(ts: list[dict], device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.stack([t[k] for t in ts])).to(device) for k in ts[0]}


def to_preds(heat: torch.Tensor, boxes: torch.Tensor, fids: list[str], classes: list[str], pp: dict,
             image_wh: tuple[int, int]) -> dict[str, list[dict]]:
    h, b = heat.float().cpu().numpy(), boxes.float().cpu().numpy()
    return {f: postprocess(h[k], b[k], classes, pp["score_thr"], pp["nms_iou"], pp["max_det"], 1.0, image_wh)
            for k, f in enumerate(fids)}


@torch.no_grad()
def predict_images(det: DinoDetector, imgs: dict[str, np.ndarray], classes: list[str], pp: dict, device: str,
                   batch: int = 4, image_wh: tuple[int, int] = (1242, 375)) -> dict[str, list[dict]]:
    det.eval()
    fids = sorted(imgs)
    out = {}
    for i in range(0, len(fids), batch):
        ch = fids[i : i + batch]
        x = torch.from_numpy(np.stack([imgs[f] for f in ch])).to(device).float() / 255.0
        out.update(to_preds(*decode_outputs(*det(x), det.stride), ch, classes, pp, image_wh))
    return out


def score(preds: dict, refs: dict, classes: list[str]) -> dict:
    return map_summary(evaluate_detections(preds, refs, classes))


def run(settings, params: dict, method: str, label_set: str = "auto", device: str = "cuda",
        backbone: str | None = None, tag: str | None = None) -> dict:
    import mlflow

    from .tracking import setup

    assert method in ("probe", "lora")
    v = params["vfm"]["det"]
    cfg = v[method]
    classes = params["classes"]
    pp = {k: v[k] for k in ("score_thr", "nms_iou", "max_det")}
    backbone = backbone or v["backbone"]
    H, W = v["input_hw"]
    seed_all(params["seed"])
    data = Path(settings.data_dir)
    ref = read_json(data / "reference" / "kitti_ref_boxes.json")
    splits = make_splits(ref, params["dataset"]["val_drive"])
    test_refs = read_json(data / "datasets" / "kitti_eval" / "eval_reference.json")
    if sorted(test_refs) != splits["test"]:
        raise RuntimeError("test split differs from P12's eval set")
    train_lab = load_label_set(data, params, label_set, splits["train"])
    val_lab = load_label_set(data, params, label_set, splits["val"])
    val_ref = load_label_set(data, params, "reference", splits["val"])

    t0 = time.perf_counter()
    imgs = {f: preprocess(load_rgb(image_path(data, f)), (H, W))[0] for f in splits["train"] + splits["val"]}
    test_imgs = {f: preprocess(load_rgb(image_path(data, f)), (H, W))[0] for f in splits["test"]}
    det = DinoDetector(build_backbone(backbone), len(classes)).to(device)
    stride = det.stride
    grid = (H // stride, W // stride)
    tgt = {(f, fl): encode_targets(train_lab[f], classes, grid, stride, flip_width=W if fl else None)
           for f in splits["train"] for fl in (False, True)}
    # flip_width=W mirrors about the padded canvas; the image is flipped the same way below
    if method == "probe":
        for p in det.backbone.parameters():
            p.requires_grad_(False)
        det.backbone.eval()
        feats = {}
        with torch.no_grad():
            for f in splits["train"]:
                x = torch.from_numpy(imgs[f]).to(device).float()[None] / 255.0
                feats[(f, False)] = det.features(x)[0].half()
                feats[(f, True)] = det.features(torch.flip(x, dims=[3]))[0].half()
            val_feats = {f: det.features(torch.from_numpy(imgs[f]).to(device).float()[None] / 255.0)[0].half()
                         for f in splits["val"]}
        groups = [{"params": det.head.parameters(), "lr": cfg["lr"]}]
    else:
        inject_lora(det.backbone, tuple(cfg["targets"]), cfg["r"], cfg["alpha"], cfg.get("dropout", 0.0))
        for p in det.head.parameters():
            p.requires_grad_(True)
        det.to(device)
        groups = [{"params": det.head.parameters(), "lr": cfg["head_lr"]},
                  {"params": [p for n, p in det.backbone.named_parameters() if "lora_" in n], "lr": cfg["lr"]}]
    prep_s = time.perf_counter() - t0
    nparams = count_params(det)
    opt = torch.optim.AdamW(groups, weight_decay=cfg.get("weight_decay", 1e-4))
    items = list(tgt)
    steps_per_epoch = int(np.ceil(len(items) / cfg["batch"]))
    total = steps_per_epoch * cfg["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total,
                                                pct_start=0.1, anneal_strategy="cos")
    rng = random.Random(params["seed"])
    history, best, best_state, best_epoch = [], -1.0, None, -1

    def val_map() -> float:
        if method == "probe":
            fids = sorted(val_feats)
            with torch.no_grad():
                hb = decode_outputs(*det.head_forward(torch.stack([val_feats[f] for f in fids]).float()), stride)
            preds = to_preds(*hb, fids, classes, pp, (1242, 375))
        else:
            preds = predict_images(det, {f: imgs[f] for f in splits["val"]}, classes, pp, device)
        return score(preds, val_lab, classes)["map50"]

    name = tag or f"dinov2-{method}-{label_set}"
    setup(settings, params["vfm"]["experiment"])
    t_train = time.perf_counter()
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({"method": method, "label_set": label_set, "backbone": backbone, "input_hw": f"{H}x{W}",
                           "trainable_params": nparams["trainable"], "total_params": nparams["total"],
                           **{f"{method}_{k}": (",".join(x) if isinstance(x, list) else x) for k, x in cfg.items()}})
        for ep in range(cfg["epochs"]):
            rng.shuffle(items)
            if method == "lora":
                det.train()
            losses = []
            for s in range(0, len(items), cfg["batch"]):
                ch = items[s : s + cfg["batch"]]
                t = _stack_targets([tgt[c] for c in ch], device)
                if method == "probe":
                    f = torch.stack([feats[c] for c in ch]).float()
                    logits, reg = det.head_forward(f)
                else:
                    x = torch.from_numpy(np.stack([imgs[f][:, :, ::-1] if fl else imgs[f] for f, fl in ch]))
                    x = x.to(device).float() / 255.0
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                        logits, reg = det(x)
                loss, parts = det_loss(logits, reg, t, stride)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in det.parameters() if p.requires_grad], 5.0)
                opt.step()
                sched.step()
                losses.append(float(loss.detach()))
            row = {"epoch": ep + 1, "loss": round(float(np.mean(losses)), 4)}
            if (ep + 1) % cfg["eval_every"] == 0 or ep + 1 == cfg["epochs"]:
                row["val_map50"] = val_map()
                if row["val_map50"] >= best:  # ties (val saturates on 19 frames): keep the later epoch
                    best, best_epoch = row["val_map50"], ep + 1
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in det.state_dict().items()
                                                if k.startswith("head.") or "lora_" in k})
                mlflow.log_metric("val_map50", row["val_map50"], step=ep + 1)
            mlflow.log_metric("train_loss", row["loss"], step=ep + 1)
            history.append(row)
            log.info("%s epoch %d %s", name, ep + 1, row)
        train_s = time.perf_counter() - t_train
        det.load_state_dict(best_state, strict=False)
        t1 = time.perf_counter()
        test_preds = predict_images(det, test_imgs, classes, pp, device)
        test_s = time.perf_counter() - t1
        res = score(test_preds, test_refs, classes)
        val_ref_res = score(predict_images(det, {f: imgs[f] for f in splits["val"]}, classes, pp, device),
                            val_ref, classes)
        mlflow.log_metric("eval_map50", res["map50"])
        for c, x in res["per_class"].items():
            if x["ap50"] is not None:
                mlflow.log_metric(f"eval_ap50_{c}", x["ap50"])
        out_dir = data / "models" / "vfm"
        out_dir.mkdir(parents=True, exist_ok=True)
        wpath = out_dir / f"{name}.pt"
        torch.save({"state": best_state, "backbone": backbone, "method": method, "label_set": label_set,
                    "num_classes": len(classes), "classes": classes, "input_hw": [H, W],
                    "lora": {k: cfg[k] for k in ("r", "alpha", "targets")} if method == "lora" else None}, wpath)
        mlflow.log_artifact(str(wpath), artifact_path="weights")
        mlflow.set_tags({"label_set": label_set, "method": method, "splits": "drive-disjoint"})
        summary = {
            "name": name, "method": method, "label_set": label_set, "backbone": backbone, "input_hw": [H, W],
            "params": nparams, "trainable_state_mb": round(wpath.stat().st_size / 1e6, 2),
            "config": cfg, "frames": {k: len(v) for k, v in splits.items()},
            "drives": {k: sorted({f.split('/')[0] for f in v}) for k, v in splits.items()},
            "train_boxes": sum(len([b for b in v if not b.get("ignore")]) for v in train_lab.values()),
            "prep_seconds": round(prep_s, 1), "train_seconds": round(train_s, 1),
            "test_infer_seconds": round(test_s, 2), "best_epoch": best_epoch, "val_map50_best": best,
            "val_map50_vs_reference": val_ref_res["map50"], "test": res, "history": history,
            "weights": str(wpath), "mlflow_run_id": run.info.run_id, "machine": machine_info(),
        }
    write_json(settings.results_dir / "vfm" / "det" / f"{name}.json", summary)
    log.info("%s: test mAP50 %.4f (val %.4f @ epoch %d)", name, res["map50"], best, best_epoch)
    return summary


def load_detector(path: str | Path, device: str = "cpu", merge: bool = True) -> DinoDetector:
    """Rebuild a trained detector from the saved head (+ LoRA) state; LoRA is merged into the weights."""
    from .lora import merge_lora

    ck = torch.load(path, map_location="cpu", weights_only=False)
    det = DinoDetector(build_backbone(ck["backbone"]), ck["num_classes"])
    if ck["lora"]:
        inject_lora(det.backbone, tuple(ck["lora"]["targets"]), ck["lora"]["r"], ck["lora"]["alpha"])
    missing = det.load_state_dict(ck["state"], strict=False)
    if missing.unexpected_keys:
        raise RuntimeError(f"unexpected keys {missing.unexpected_keys[:5]}")
    if ck["lora"] and merge:
        merge_lora(det.backbone)
    return det.to(device).eval()
