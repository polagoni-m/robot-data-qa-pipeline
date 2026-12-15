"""Stage 3c: evaluation gate -> ONNX export -> parity check -> MLflow registry promotion."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .utils import log, read_json, write_json


def decide(baseline_map: float, candidate_map: float, min_improvement: float,
           parity_ok: bool | None = None, metric: str = "mAP50") -> dict:
    """Promotion rule: candidate metric (default mAP@0.5) must beat the baseline by >= min_improvement and,
    once exported, the ONNX model must match the PyTorch model within tolerance."""
    delta = candidate_map - baseline_map
    reasons = []
    metric_ok = delta >= min_improvement - 1e-12
    reasons.append(f"{metric} {candidate_map:.4f} vs baseline {baseline_map:.4f} (delta {delta:+.4f}, "
                   f"required >= {min_improvement:+.4f}): {'pass' if metric_ok else 'fail'}")
    if parity_ok is not None:
        reasons.append(f"ONNX parity: {'pass' if parity_ok else 'fail'}")
    promote = metric_ok and (parity_ok is not False)
    return {"metric_ok": metric_ok, "delta": round(delta, 4), "promote": bool(promote), "reasons": reasons}


def letterbox(img: np.ndarray, size: int) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top : top + nh, left : left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out


def export_onnx(weights: str, imgsz: int) -> Path:
    from ultralytics import YOLO

    return Path(YOLO(weights).export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False,
                                     device="cpu", verbose=False))


def parity(weights: str, onnx_path: Path, images: list[Path], imgsz: int, atol: float, rtol: float = 1e-3) -> dict:
    """np.allclose-style check on raw head outputs: |pt - ort| <= atol + rtol * |pt| for every element."""
    import onnxruntime as ort
    import torch
    from PIL import Image
    from ultralytics import YOLO

    net = YOLO(weights).model.float().eval().cpu()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    max_abs, max_rel, times_t, times_o, ok = 0.0, 0.0, [], [], True
    for k, p in enumerate(images):
        x = letterbox(np.asarray(Image.open(p).convert("RGB")), imgsz)
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None]).astype(np.float32) / 255.0
        t0 = time.perf_counter()
        with torch.inference_mode():
            yt = net(torch.from_numpy(x))
        yt = (yt[0] if isinstance(yt, (list, tuple)) else yt).numpy()
        t1 = time.perf_counter()
        yo = sess.run(None, {name: x})[0]
        t2 = time.perf_counter()
        if k > 0:  # first image = warm-up
            times_t.append(t1 - t0)
            times_o.append(t2 - t1)
        d = np.abs(yt - yo)
        ok = ok and bool(np.all(d <= atol + rtol * np.abs(yt)))
        max_abs = max(max_abs, float(d.max()))
        max_rel = max(max_rel, float((d / (np.abs(yt) + 1e-3)).max()))
    return {"images": len(images), "output_shape": list(yo.shape), "max_abs_diff": max_abs,
            "max_rel_diff": max_rel, "atol": atol, "rtol": rtol, "pass": ok,
            "cpu_ms_pytorch_median": round(1000 * float(np.median(times_t)), 2),
            "cpu_ms_onnxruntime_median": round(1000 * float(np.median(times_o)), 2)}


def _register(settings, run_id: str, onnx_path: Path, decision: dict, model_name: str,
              description: str = "YOLOv8n fine-tuned on auto-labelled KITTI frames") -> dict:
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(settings.mlflow_uri)
    client = MlflowClient()
    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifact(str(onnx_path), artifact_path="onnx")
        mlflow.log_metric("gate_delta_map50", decision["delta"])
        mlflow.set_tag("gate_decision", "promoted" if decision["promote"] else "rejected")
    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(model_name, description=description)
    src = client.get_run(run_id).info.artifact_uri + "/weights"
    mv = client.create_model_version(model_name, source=src, run_id=run_id,
                                     tags={"gate": "promoted" if decision["promote"] else "rejected"})
    if decision["promote"]:
        client.set_registered_model_alias(model_name, "champion", mv.version)
    else:
        client.set_registered_model_alias(model_name, "rejected-latest", mv.version)
    aliases = client.get_registered_model(model_name).aliases
    return {"model": model_name, "version": mv.version, "aliases": dict(aliases)}


def run(settings, params: dict, label_set: str = "auto", register: bool = True) -> dict:
    from .detector import YoloDetector
    from .evaluate import evaluate
    from .train import MODEL_NAME

    g = params["gate"]
    imgsz = params["train"]["imgsz"]
    tr = read_json(settings.results_dir / "train" / "train_summary.json")
    base, cand = tr["baseline"], tr["candidates"][label_set]
    dec = decide(base["map50"], cand["map50"], g["min_improvement"])
    out = {"label_set": label_set, "baseline_map50": base["map50"], "candidate_map50": cand["map50"],
           "min_improvement": g["min_improvement"], "metric_gate": dec, "final": dec, "onnx": None}
    # export + parity run for every candidate (a rejected model is still exported for the audit trail)
    if g.get("export", True):
        onnx_path = export_onnx(cand["weights"], imgsz)
        eval_root = settings.data_dir / "datasets" / "kitti_eval"
        all_imgs = sorted((eval_root / "images" / "eval").glob("*.jpg"))
        imgs = all_imgs[:: max(1, len(all_imgs) // 10)][:10]
        par = parity(cand["weights"], onnx_path, imgs, imgsz, g["onnx_atol"], g.get("onnx_rtol", 1e-3))
        # detection-level parity: same eval through PyTorch (CPU) and ONNX Runtime (CPU)
        m_pt = evaluate(YoloDetector(cand["weights"], "cpu", imgsz, g["conf"]), eval_root, params["classes"])["map50"]
        m_ox = evaluate(YoloDetector(str(onnx_path), "cpu", imgsz, g["conf"]), eval_root, params["classes"])["map50"]
        par.update({"map50_pytorch_cpu": m_pt, "map50_onnxruntime_cpu": m_ox,
                    "map50_abs_diff": round(abs(m_pt - m_ox), 4)})
        dec = decide(base["map50"], cand["map50"], g["min_improvement"], par["pass"])
        out.update({"onnx": str(onnx_path), "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 2), "parity": par,
                    "final": dec})
        write_json(settings.results_dir / "gate" / "onnx_parity.json", par)
    if register:
        try:
            out["registry"] = _register(settings, cand["mlflow_run_id"], Path(out["onnx"]) if out["onnx"] else
                                        Path(cand["weights"]), out["final"], g.get("model_name", MODEL_NAME))
        except Exception as e:  # registry problems must not hide the gate decision
            log.warning("registry update failed: %s", e)
            out["registry"] = {"error": str(e)[:300]}
    out["decision"] = "PROMOTED" if out["final"]["promote"] else "REJECTED"
    write_json(settings.results_dir / "gate" / "gate.json", out)
    log.info("gate: %s %s", out["decision"], out["final"]["reasons"])
    return out
