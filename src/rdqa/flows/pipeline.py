"""Prefect flow: ingest -> QC -> auto-label -> quality/mining/review -> split -> train -> gate/export -> drift.

    python -m rdqa.flows.pipeline --profile full --device cuda      # host GPU run against the compose stack
    python -m rdqa.flows.pipeline --profile reduced --device cpu    # compose `pipeline` service / kind Job
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import uuid
from datetime import datetime, timezone

from prefect import flow, get_run_logger, task

from .. import stages
from ..catalog import StageRun, init_db, session_factory
from ..utils import machine_info, write_json


def _record(settings, run_id: str, stage: str, dt: float, status: str, info: dict) -> None:
    try:
        with session_factory(settings.db_url)() as s:
            s.add(StageRun(run_id=run_id, stage=stage, duration_s=dt, status=status,
                           info=json.loads(json.dumps(info, default=str))))
            s.commit()
    except Exception:  # timing bookkeeping must never fail the pipeline
        pass


def _timed(name: str, fn, ctx: dict, *args, **kw):
    log = get_run_logger()
    t0 = time.perf_counter()
    try:
        out = fn(*args, **kw)
        status = "ok"
    except Exception as e:
        out, status = {"error": f"{type(e).__name__}: {e}"[:500]}, "failed"
        raise
    finally:
        dt = time.perf_counter() - t0
        ctx["stages"].append({"stage": name, "seconds": round(dt, 2), "status": status})
        _record(ctx["settings"], ctx["run_id"], name, dt, status, out if isinstance(out, dict) else {})
        log.info("stage %s %s in %.1fs: %s", name, status, dt, json.dumps(out, default=str)[:400])
    return out


@task(name="ingest+qc")
def t_ingest(ctx, fresh):
    return _timed("ingest_qc", stages.ingest, ctx, ctx["settings"], ctx["params"], fresh)


@task(name="auto-label")
def t_autolabel(ctx):
    return _timed("autolabel", stages.autolabel, ctx, ctx["settings"], ctx["params"], ctx["device"])


@task(name="label-quality+mining+review")
def t_quality(ctx):
    return _timed("quality_mining_review", stages.quality, ctx, ctx["settings"], ctx["params"], ctx["device"])


@task(name="split+version")
def t_dataset(ctx):
    return _timed("split_dataset", stages.dataset, ctx, ctx["settings"], ctx["params"])


@task(name="train+track")
def t_train(ctx):
    return _timed("train", stages.train, ctx, ctx["settings"], ctx["params"], ctx["device"])


@task(name="gate+export")
def t_gate(ctx):
    return _timed("gate_export", stages.gate, ctx, ctx["settings"], ctx["params"])


@task(name="drift")
def t_drift(ctx):
    return _timed("drift", stages.drift, ctx, ctx["settings"], ctx["params"], ctx["device"])


@task(name="dvc-lineage")
def t_dvc(ctx):
    def _run():
        out = {}
        for cmd in (["dvc", "commit", "-f"], ["dvc", "push"]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            out[" ".join(cmd)] = {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-300:]}
            if r.returncode != 0:
                raise RuntimeError(f"{cmd} failed: {r.stderr[-300:]}")
        return out

    return _timed("dvc_commit_push", _run, ctx)


@flow(name="rdqa-pipeline")
def pipeline(profile: str = "full", device: str = "cuda", fresh: bool = True, dvc: bool = False) -> dict:
    from ..train import _quiet_ultralytics

    _quiet_ultralytics()
    settings = stages.settings_for(profile)
    params = stages.params_for(profile)
    stages.save_effective_params(settings, params, profile)
    init_db(settings.db_url, drop=fresh)
    ctx = {"settings": settings, "params": params, "device": device, "run_id": uuid.uuid4().hex[:12], "stages": []}
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    t_ingest(ctx, fresh)
    t_autolabel(ctx)
    t_quality(ctx)
    t_dataset(ctx)
    t_train(ctx)
    gate = t_gate(ctx)
    t_drift(ctx)
    if dvc:
        t_dvc(ctx)
    total = time.perf_counter() - t0
    summary = {"profile": profile, "device": device, "run_id": ctx["run_id"], "started_utc": started,
               "total_seconds": round(total, 1), "stages": ctx["stages"], "gate": gate,
               "executor": os.environ.get("RDQA_EXECUTOR", "host"), "machine": machine_info()}
    write_json(settings.results_dir / "pipeline" / f"runtime_{profile}_{summary['executor']}.json", summary)
    return summary


def main() -> None:
    from ..utils import setup_logging

    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["full", "reduced"], default="full")
    ap.add_argument("--device", default=os.environ.get("RDQA_DEVICE", "cuda"))
    ap.add_argument("--keep-db", action="store_true", help="do not drop and recreate the catalog tables")
    ap.add_argument("--dvc", action="store_true", help="record outputs in dvc.lock and push to the DVC remote")
    a = ap.parse_args()
    os.environ["RDQA_DEVICE"] = a.device
    if a.device == "cpu" and os.environ.get("RDQA_CPU_THREADS"):
        import torch

        torch.set_num_threads(int(os.environ["RDQA_CPU_THREADS"]))
    out = pipeline(profile=a.profile, device=a.device, fresh=not a.keep_db, dvc=a.dvc)
    print(json.dumps({k: out[k] for k in ("profile", "total_seconds", "stages")}, indent=1))


if __name__ == "__main__":
    main()
