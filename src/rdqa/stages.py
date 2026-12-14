"""Stage entry points shared by the CLI (used by dvc.yaml) and the Prefect flow."""

from __future__ import annotations

import copy
from pathlib import Path

from .config import Settings, get_settings, load_params
from .utils import read_json, write_json

# Reduced profile: CPU-only, small subset; used by the Docker Compose run, the kind Job and CI smoke runs.
REDUCED = {
    "kitti": {"max_frames": 16},
    "lerobot": {"max_episodes": 40, "fault_copies": 20, "faults_per_type": 2},
    "qc": {"frame_fault_copies": 16, "faults_per_type": 2},
    "autolabel": {"audit_fraction": 0.5},
    "dataset": {"label_sets": ["auto"]},
    "train": {"epochs": 2, "imgsz": 320, "batch": 4, "workers": 0, "experiment": "rdqa-detector-reduced"},
    "gate": {"model_name": "rdqa-kitti-yolov8n-reduced"},
    "drift": {"window": 8, "n_windows": 50, "severities": [1, 3, 5]},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def params_for(profile: str) -> dict:
    p = load_params()
    return _merge(p, REDUCED) if profile == "reduced" else p


def ingest(s: Settings, p: dict, fresh: bool = False) -> dict:
    from . import ingest as m

    out = m.run(s, p, fresh=fresh)
    return {"kitti_frames": out["kitti"]["frames_per_split"], "episodes": out["lerobot"]["episodes"],
            "faults": [(r["fault"], r["injected"], r["detected_by_expected_check"]) for r in out["faults"]["table"]]}


def autolabel(s: Settings, p: dict, device: str) -> dict:
    from . import autolabel as m

    return m.run(s, p, device=device)


def quality(s: Settings, p: dict, device: str) -> dict:
    from . import labelquality, mining
    from .review import oracle

    lq = labelquality.run(s, p)
    mn = mining.run(s, p, device=device)
    rv = oracle.run(s, p)
    keep = p["autolabel"]["keep_score"]
    at_keep = next((r for r in lq["audit"]["all_classes"] if abs(r["threshold"] - keep) < 1e-9), None)
    return {"audit_at_keep_score": at_keep, "queued": mn["queued_frames"],
            "review_actions": rv["actions"]}


def dataset(s: Settings, p: dict) -> dict:
    from . import dataset as m

    return m.run(s, p)


def train(s: Settings, p: dict, device: str) -> dict:
    from . import train as m

    out = m.run(s, p, device=device)
    return {"baseline_map50": out["baseline"]["map50"],
            **{f"{k}_map50": v["map50"] for k, v in out["candidates"].items()}}


def gate(s: Settings, p: dict) -> dict:
    from . import gate as m

    out = m.run(s, p)
    return {"decision": out["decision"], "reasons": out["final"]["reasons"]}


def drift(s: Settings, p: dict, device: str) -> dict:
    from . import drift as m

    g = read_json(s.results_dir / "gate" / "gate.json")
    tr = read_json(s.results_dir / "train" / "train_summary.json")
    weights = tr["candidates"][g["label_set"]]["weights"]
    out = m.run(s, p, det_weights=weights, device=device)
    return {"false_alarm_psi": out["false_alarm_rate_psi"], "false_alarm_ks": out["false_alarm_rate_ks"]}


def settings_for(profile: str) -> Settings:
    s = get_settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    Path(s.results_dir).mkdir(parents=True, exist_ok=True)
    return s


def save_effective_params(s: Settings, p: dict, profile: str) -> None:
    write_json(s.results_dir / "pipeline" / f"params_effective_{profile}.json", p)
