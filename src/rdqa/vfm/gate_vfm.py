"""Run the VFM candidates through P12's promotion gate (rdqa.gate.decide + MLflow registry).

Detector candidates (DINOv2 linear probe, DINOv2 LoRA; both trained on P12's auto-labels) are compared
with P12's gate baseline, the COCO-pretrained YOLOv8n with zero-shot class mapping, on the same 119 eval
frames and the same AP@0.5 evaluator. The SAM decoder fine-tune is compared with the zero-shot SlimSAM
decoder (the segmenter P12 auto-labels with) on mean mask IoU. Same rule for both: beat the baseline by
>= gate.min_improvement and pass ONNX parity (np.allclose-style, gate.onnx_atol / gate.onnx_rtol).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..gate import _register, decide
from ..utils import log, read_json, write_json
from .data import image_path, load_rgb
from .dinodet import preprocess

DET_MODEL_NAME = "rdqa-kitti-dinov2s-det"
SAM_MODEL_NAME = "rdqa-slimsam-decoder-kitti"


def _register_safe(settings, run_id, onnx_path, decision, name, description) -> dict:
    try:
        return _register(settings, run_id, Path(onnx_path), decision, name, description)
    except Exception as e:  # registry problems must not hide the gate decision
        log.warning("registry update failed: %s", e)
        return {"error": str(e)[:300]}


def gate_detectors(settings, params: dict, names: list[str], recompute_baseline: bool = True,
                   device: str = "cuda") -> dict:
    from .export import detector_parity, export_detector
    from .train_det import load_detector

    g = params["gate"]
    v = params["vfm"]["det"]
    classes = params["classes"]
    data = Path(settings.data_dir)
    tr = read_json(settings.results_dir / "train" / "train_summary.json")
    base = {"model": "YOLOv8n COCO, zero-shot class mapping (P12 gate baseline)",
            "map50_recorded": tr["baseline"]["map50"], "per_class_recorded": tr["baseline"]["per_class"]}
    if recompute_baseline:
        from ..detector import YoloDetector
        from ..evaluate import evaluate
        from ..fetch_models import yolo_weights

        det = YoloDetector(str(yolo_weights(params)), device=device, imgsz=params["train"]["imgsz"], conf=g["conf"])
        base["map50_recomputed"] = evaluate(det, data / "datasets" / "kitti_eval", classes)["map50"]
    baseline = base["map50_recorded"]
    test_ids = sorted(read_json(data / "datasets" / "kitti_eval" / "eval_reference.json"))
    par_ids = test_ids[:: max(1, len(test_ids) // 10)][:10]
    par_inputs = [preprocess(load_rgb(image_path(data, f)), tuple(v["input_hw"]))[0] for f in par_ids]
    out = {"baseline": base, "min_improvement": g["min_improvement"], "candidates": {}}
    for name in names:
        s = read_json(settings.results_dir / "vfm" / "det" / f"{name}.json")
        det = load_detector(s["weights"], "cpu", merge=True)
        onnx_path = export_detector(det, data / "models" / "vfm" / f"{name}.onnx", tuple(v["input_hw"]),
                                    classes=classes)
        pp = {k: v[k] for k in ("score_thr", "nms_iou", "max_det")}
        par = detector_parity(det, onnx_path, par_inputs, classes, g["onnx_atol"], g["onnx_rtol"], pp)
        par_b4 = detector_parity(det, onnx_path, par_inputs[:8], classes, g["onnx_atol"], g["onnx_rtol"], pp, batch=4)
        ok = par["pass"] and par_b4["pass"]
        dec = decide(baseline, s["test"]["map50"], g["min_improvement"], ok, metric="mAP50")
        rec = {"method": s["method"], "label_set": s["label_set"], "candidate_map50": s["test"]["map50"],
               "per_class": s["test"]["per_class"], "onnx": str(onnx_path),
               "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 2), "parity_batch1": par,
               "parity_batch4": par_b4, "decision": "PROMOTED" if dec["promote"] else "REJECTED", "final": dec}
        rec["registry"] = _register_safe(settings, s["mlflow_run_id"], onnx_path, dec, DET_MODEL_NAME,
                                         "DINOv2 ViT-S/14 dense detector (probe or LoRA) on auto-labelled KITTI frames")
        out["candidates"][name] = rec
        write_json(settings.results_dir / "vfm" / "gate" / f"onnx_parity_{name}.json",
                   {"batch1": par, "batch4": par_b4})
        log.info("gate %s: %s %s", name, rec["decision"], dec["reasons"])
    write_json(settings.results_dir / "vfm" / "gate" / "gate_det.json", out)
    return out


def gate_sam(settings, params: dict) -> dict:
    import torch

    from .export import export_sam_decoder, sam_parity
    from .refmask import KittiMaskSource
    from .sam_ft import load_sam, sam_splits, scale_boxes

    g = params["gate"]
    cfg = params["vfm"]["sam"]
    s = read_json(settings.results_dir / "vfm" / "sam" / "sam_decoder_ft.json")
    pr = s["primary_prompt"]
    baseline = s["zero_shot"]["test"][pr]["mean_iou"]
    cand = s["fine_tuned"]["test"][pr]["mean_iou"]
    sam, processor = load_sam(cfg["model"], "cpu")
    sam.mask_decoder.load_state_dict(torch.load(s["weights"], map_location="cpu")["mask_decoder"])
    data = Path(settings.data_dir)
    onnx_path = export_sam_decoder(sam, data / "models" / "vfm" / "slimsam-decoder-ft.onnx")
    ref = read_json(data / "reference" / "kitti_ref_boxes.json")
    test_ids = sam_splits(settings.results_dir, ref, params["dataset"]["val_drive"])["test"]
    src = KittiMaskSource(settings.kitti_root, params["kitti"]["ref"], cfg["ground_margin_m"], cfg["min_points"])
    samples = []
    for f in test_ids[:: max(1, len(test_ids) // 10)][:10]:
        img = load_rgb(src.image_path(f))
        objs = src.objects(f, img.shape[:2])
        if not objs:
            continue
        with torch.no_grad():
            emb = sam.get_image_embeddings(processor(images=img, return_tensors="pt")["pixel_values"])
        samples.append((emb, scale_boxes(np.array([o.tight_box for o in objs]), img.shape[:2])))
    par = sam_parity(sam, onnx_path, samples, g["onnx_atol"], g["onnx_rtol"])
    dec = decide(baseline, cand, g["min_improvement"], par["pass"], metric=f"mask mIoU ({pr} box prompt)")
    out = {"baseline": {"model": f"{cfg['model']} zero-shot decoder (P12's segmenter)", "mean_iou": baseline},
           "candidate": {"model": "same encoder, fine-tuned mask decoder", "mean_iou": cand},
           "metric": f"mean mask IoU on the test frames, {pr} box prompts", "min_improvement": g["min_improvement"],
           "other_prompt": {k: {"zero_shot": s["zero_shot"]["test"][k]["mean_iou"],
                                "fine_tuned": s["fine_tuned"]["test"][k]["mean_iou"]}
                            for k in s["zero_shot"]["test"] if k != pr},
           "onnx": str(onnx_path), "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 2), "parity": par,
           "final": dec, "decision": "PROMOTED" if dec["promote"] else "REJECTED"}
    out["registry"] = _register_safe(settings, s["mlflow_run_id"], onnx_path, dec, SAM_MODEL_NAME,
                                     "SlimSAM-50 with a mask decoder fine-tuned on LiDAR-derived KITTI masks")
    write_json(settings.results_dir / "vfm" / "gate" / "onnx_parity_sam_decoder.json", par)
    write_json(settings.results_dir / "vfm" / "gate" / "gate_sam.json", out)
    log.info("gate sam: %s %s", out["decision"], dec["reasons"])
    return out


def run(settings, params: dict, det_names: list[str], sam: bool = True, device: str = "cuda") -> dict:
    from .tracking import setup

    setup(settings, params["vfm"]["experiment"])
    out = {}
    if det_names:
        out["det"] = gate_detectors(settings, params, det_names, device=device)
    if sam:
        out["sam"] = gate_sam(settings, params)
    return out
