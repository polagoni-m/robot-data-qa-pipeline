"""Stage 3b: fine-tune YOLOv8n on auto-labels, evaluate against the baseline, track in MLflow."""

from __future__ import annotations

import csv
import shutil
import time
from pathlib import Path

from .detector import YoloDetector
from .evaluate import evaluate
from .fetch_models import yolo_weights
from .utils import log, machine_info, write_json

EXPERIMENT = "rdqa-detector"
MODEL_NAME = "rdqa-kitti-yolov8n"


def _quiet_ultralytics() -> None:
    from ultralytics import settings as yset

    # no third-party loggers, no telemetry
    yset.update({k: False for k in ("mlflow", "sync", "tensorboard", "wandb", "clearml", "comet", "dvc",
                                    "raytune", "vscode_msg", "openvino_msg") if k in yset})


def models_dir(settings) -> Path:
    return Path(settings.data_dir) / "models"


def train_one(settings, params: dict, label_set: str, device: str) -> dict:
    from ultralytics import YOLO

    tp = params["train"]
    data_root = settings.data_dir / "datasets" / f"kitti_{label_set}"
    project = settings.data_dir / "train_runs"
    model = YOLO(str(yolo_weights(params)))
    t0 = time.perf_counter()
    model.train(data=str(data_root / "data.yaml"), epochs=tp["epochs"], imgsz=tp["imgsz"], batch=tp["batch"],
                workers=tp["workers"], device=0 if device == "cuda" else "cpu", project=str(project), name=label_set,
                exist_ok=True, amp=False, plots=False, seed=params["seed"], deterministic=True, patience=tp["patience"],
                verbose=False, fraction=tp.get("fraction", 1.0))
    train_s = time.perf_counter() - t0
    run_dir = project / label_set
    best = run_dir / "weights" / "best.pt"
    md = models_dir(settings)
    md.mkdir(parents=True, exist_ok=True)
    out_pt = md / f"candidate_{label_set}.pt"
    shutil.copy(best, out_pt)
    rows = list(csv.DictReader(open(run_dir / "results.csv")))
    return {"weights": str(out_pt), "train_seconds": round(train_s, 1), "epochs": len(rows), "history": rows,
            "run_dir": str(run_dir)}


def run(settings, params: dict, device: str | None = None) -> dict:
    import mlflow

    _quiet_ultralytics()
    device = device or settings.device
    classes = params["classes"]
    eval_root = settings.data_dir / "datasets" / "kitti_eval"
    if settings.storage_backend == "s3":  # the MLflow server stores artifacts in this bucket
        from .storage import get_store

        get_store(settings, bucket="rdqa-mlflow")
    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment(params["train"].get("experiment", EXPERIMENT))
    summary = {"machine": machine_info(), "device": device}

    # baseline: COCO-pretrained YOLOv8n, zero-shot class mapping
    base_det = YoloDetector(str(yolo_weights(params)), device=device, imgsz=params["train"]["imgsz"],
                            conf=params["gate"]["conf"])
    with mlflow.start_run(run_name="baseline-coco-zeroshot") as r:
        base = evaluate(base_det, eval_root, classes)
        mlflow.log_params({"model": params["train"]["model"], "training": "none (COCO pretrained, zero-shot)",
                           "imgsz": params["train"]["imgsz"]})
        mlflow.log_metric("eval_map50", base["map50"])
        for c, v in base["per_class"].items():
            if v["ap50"] is not None:
                mlflow.log_metric(f"eval_ap50_{c}", v["ap50"])
        summary["baseline"] = {**base, "mlflow_run_id": r.info.run_id}
    log.info("baseline mAP50 %.4f", base["map50"])

    summary["candidates"] = {}
    for ls in params["dataset"]["label_sets"]:
        manifest = settings.data_dir / "datasets" / f"kitti_{ls}" / "manifest.json"
        with mlflow.start_run(run_name=f"finetune-{ls}") as r:
            tr = train_one(settings, params, ls, device)
            mlflow.log_params({**{f"train_{k}": v for k, v in params["train"].items()}, "label_set": ls,
                               "keep_score": params["autolabel"]["keep_score"]})
            for i, row in enumerate(tr["history"]):
                for k in ("metrics/mAP50(B)", "train/box_loss", "train/cls_loss", "val/box_loss"):
                    if k in row and row[k].strip():
                        mlflow.log_metric(k.replace("(", "_").replace(")", "").replace("/", "_"),
                                          float(row[k]), step=i)
            det = YoloDetector(tr["weights"], device=device, imgsz=params["train"]["imgsz"],
                               conf=params["gate"]["conf"])
            ev = evaluate(det, eval_root, classes)
            mlflow.log_metric("eval_map50", ev["map50"])
            for c, v in ev["per_class"].items():
                if v["ap50"] is not None:
                    mlflow.log_metric(f"eval_ap50_{c}", v["ap50"])
            mlflow.log_metric("train_seconds", tr["train_seconds"])
            mlflow.log_artifact(tr["weights"], artifact_path="weights")
            mlflow.log_artifact(str(manifest), artifact_path="dataset")
            mlflow.log_artifact(str(Path(tr["run_dir"]) / "results.csv"), artifact_path="training")
            mlflow.set_tags({"dataset_manifest_sha256": _sha(manifest), "label_set": ls})
            summary["candidates"][ls] = {**ev, "train_seconds": tr["train_seconds"], "epochs": tr["epochs"],
                                         "weights": tr["weights"], "mlflow_run_id": r.info.run_id}
        log.info("candidate %s mAP50 %.4f", ls, ev["map50"])
    write_json(settings.results_dir / "train" / "train_summary.json", summary)
    return summary


def _sha(p: Path) -> str:
    import json

    return json.loads(Path(p).read_text()).get("manifest_sha256", "")
