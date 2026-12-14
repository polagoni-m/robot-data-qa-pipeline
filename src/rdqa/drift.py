"""Stage 4: input/prediction drift monitor (PSI + two-sample KS) with controlled synthetic shifts.

Reference = train_pool frames. Monitored windows of N frames are drawn from
- heldout (same drives, frames not used for training)  -> false-alarm rate
- heldout with darken / fog / blur at severities 1..5 -> detection rate vs severity
- newsite (a drive never used anywhere else)          -> alert rate on a real location change
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy.stats import ks_2samp

from .utils import log, write_json


# ------------------------------------------------------------------ statistics
def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index with quantile bins taken from the reference sample."""
    ref = np.asarray(ref, dtype=np.float64)
    cur = np.asarray(cur, dtype=np.float64)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.array([ref.min() - 1e-9, ref.max() + 1e-9])
    inner = edges[1:-1]
    r = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=len(inner) + 1) / len(ref)
    c = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=len(inner) + 1) / len(cur)
    r = np.clip(r, eps, None)
    c = np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def ks_pvalue(ref: np.ndarray, cur: np.ndarray) -> float:
    return float(ks_2samp(ref, cur).pvalue)


def window_alert(ref_feats: dict[str, np.ndarray], cur_feats: dict[str, np.ndarray], psi_thr: float,
                 ks_alpha: float, bins: int) -> dict:
    psis = {k: psi(ref_feats[k], cur_feats[k], bins) for k in ref_feats}
    pvals = {k: ks_pvalue(ref_feats[k], cur_feats[k]) for k in ref_feats}
    m = len(ref_feats)
    return {"psi": psis, "ks_p": pvals, "psi_alert": any(v > psi_thr for v in psis.values()),
            "ks_alert": any(p < ks_alpha / m for p in pvals.values())}


# ------------------------------------------------------------------ shifts
def apply_shift(rgb: np.ndarray, kind: str, severity: int) -> np.ndarray:
    import cv2

    x = rgb.astype(np.float32)
    if kind == "darken":
        x = x * (1.0 - 0.04 * severity)  # 4% .. 20% darker
    elif kind == "fog":
        a = 0.04 * severity  # 4% .. 20% blend towards grey
        x = (1 - a) * x + a * 200.0
    elif kind == "blur":
        s = 0.4 * severity  # Gaussian sigma 0.4 .. 2.0 px
        x = cv2.GaussianBlur(x, (0, 0), sigmaX=s, sigmaY=s)
    elif kind != "none":
        raise ValueError(kind)
    return np.clip(x, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ features
class FeatureExtractor:
    """Image statistics + ImageNet ResNet-18 embedding + detector confidence."""

    def __init__(self, det_weights: str | None, device: str = "cuda", imgsz: int = 960):
        import torch
        import torchvision

        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        net = torchvision.models.resnet18(weights=w)
        net.fc = torch.nn.Identity()
        self.net = net.eval().to(self.device)
        self.tf = w.transforms()
        self.det = None
        if det_weights:
            from ultralytics import YOLO

            self.det = YOLO(det_weights)
        self.imgsz = imgsz

    def __call__(self, imgs: list[np.ndarray]) -> dict[str, np.ndarray]:
        import cv2
        import torch

        gray = [cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in imgs]
        hsv = [cv2.cvtColor(i, cv2.COLOR_RGB2HSV) for i in imgs]
        out = {
            "brightness": np.array([g.mean() for g in gray]),
            "contrast": np.array([g.std() for g in gray]),
            "sharpness": np.array([np.log1p(cv2.Laplacian(g, cv2.CV_64F).var()) for g in gray]),
            "saturation": np.array([h[..., 1].mean() for h in hsv]),
        }
        x = torch.stack([self.tf(Image.fromarray(i)) for i in imgs]).to(self.device)
        with torch.inference_mode():
            out["embedding"] = self.net(x).float().cpu().numpy()
        if self.det is not None:
            res = self.det.predict(imgs, imgsz=self.imgsz, conf=0.05, verbose=False,
                                   device=0 if self.device == "cuda" else "cpu")
            confs = []
            for r in res:
                c = r.boxes.conf.cpu().numpy()
                c = np.sort(c)[::-1][:5]
                confs.append(float(c.mean()) if len(c) else 0.0)
            out["det_conf_top5"] = np.array(confs)
        return out


def _batched(fx, imgs, bs=16):
    parts = [fx(imgs[i : i + bs]) for i in range(0, len(imgs), bs)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def project(feats: dict, pca) -> dict[str, np.ndarray]:
    out = {k: v for k, v in feats.items() if k != "embedding"}
    z = pca.transform(feats["embedding"])
    for i in range(z.shape[1]):
        out[f"emb_pc{i + 1}"] = z[:, i]
    return out


def run(settings, params: dict, det_weights: str | None = None, device: str | None = None) -> dict:
    from sklearn.decomposition import PCA
    from sqlalchemy import select

    from .catalog import Asset, session_factory
    from .storage import get_store

    dp = params["drift"]
    rng = np.random.default_rng(params["seed"])
    store = get_store(settings)
    Session = session_factory(settings.db_url)
    with Session() as s:
        assets = list(s.scalars(select(Asset).where(Asset.kind == "kitti_frame", Asset.variant == "clean")))
    by_split: dict[str, list[np.ndarray]] = {}
    for a in sorted(assets, key=lambda a: a.uid):
        if a.split in ("train_pool", "heldout", "newsite"):
            by_split.setdefault(a.split, []).append(
                np.asarray(Image.open(io.BytesIO(store.get(a.meta["key"]))).convert("RGB")))
    fx = FeatureExtractor(det_weights, device or settings.device, params["train"]["imgsz"])
    ref_raw = _batched(fx, by_split["train_pool"])
    pca = PCA(n_components=dp.get("pca_components", 4), random_state=params["seed"]).fit(ref_raw["embedding"])
    ref = project(ref_raw, pca)
    conditions = {"heldout/none/0": [*by_split["heldout"]], "newsite/none/0": [*by_split["newsite"]]}
    for kind in dp["shifts"]:
        for sev in dp["severities"]:
            conditions[f"heldout/{kind}/{sev}"] = [apply_shift(i, kind, sev) for i in by_split["heldout"]]
    feats = {}
    for name, imgs in conditions.items():
        feats[name] = project(_batched(fx, imgs), pca)
        log.info("drift features: %s (%d frames)", name, len(imgs))

    rows = []
    for name, f in feats.items():
        n = len(next(iter(f.values())))
        win = min(dp["window"], n)
        psi_hits = ks_hits = 0
        for _ in range(dp["n_windows"]):
            idx = rng.choice(n, size=win, replace=False)
            w = window_alert(ref, {k: v[idx] for k, v in f.items()}, dp["psi_threshold"], dp["ks_alpha"],
                             dp["psi_bins"])
            psi_hits += w["psi_alert"]
            ks_hits += w["ks_alert"]
        full = window_alert(ref, f, dp["psi_threshold"], dp["ks_alpha"], dp["psi_bins"])
        split, kind, sev = name.split("/")
        rows.append({"condition": name, "split": split, "shift": kind, "severity": int(sev), "frames": n,
                     "window": win, "psi_alert_rate": round(psi_hits / dp["n_windows"], 4),
                     "ks_alert_rate": round(ks_hits / dp["n_windows"], 4),
                     "max_psi_full": round(max(full["psi"].values()), 4),
                     "max_psi_feature": max(full["psi"], key=full["psi"].get),
                     "psi_full": {k: round(v, 4) for k, v in full["psi"].items()}})
    res = {
        "reference": f"train_pool ({len(by_split['train_pool'])} frames)",
        "features": list(ref.keys()),
        "rule": f"alert if any feature PSI > {dp['psi_threshold']} (psi) / any KS p < {dp['ks_alpha']}/n_features (ks)",
        "windows_per_condition": dp["n_windows"],
        "detector_weights": det_weights,
        "rows": rows,
        "false_alarm_rate_psi": next(r["psi_alert_rate"] for r in rows if r["condition"] == "heldout/none/0"),
        "false_alarm_rate_ks": next(r["ks_alert_rate"] for r in rows if r["condition"] == "heldout/none/0"),
    }
    write_json(settings.results_dir / "drift" / "drift_report.json", res)
    import pandas as pd

    pd.DataFrame([{k: v for k, v in r.items() if k != "psi_full"} for r in rows]).to_csv(
        settings.results_dir / "drift" / "drift_table.csv", index=False)
    return res
