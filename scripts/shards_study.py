"""PyTorch DataLoader throughput study: WebDataset vs Parquet vs one-file-per-field, local disk vs
MinIO (S3), shard size, num_workers, shuffle buffer, and an optional small GPU step.

Phases:
  prep     pack the study subsets (KITTI drives 0009 + 0023; LeRobot first 100 episodes) at three shard
           sizes in both formats, extract the per-file baseline, upload everything to MinIO
  grid     samples/s and MB/s vs num_workers {0,1,2,4,8} x layout x shard size x {local, s3}
  shuffle  shuffle-buffer sizes (local, medium shards, 4 workers): throughput and batch mixing
  gpu      pin_memory / AMP into a tiny conv-net step on the GPU (skipped if the GPU is busy)
  summary  medians + spread -> throughput_summary.csv, plots

Every config is read once untimed (warm-up), then timed --reps times. Raw rows are appended to
results/shards/throughput_raw.jsonl; reruns skip configs already recorded.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from rdqa.config import REPO_ROOT, get_settings, load_params
from rdqa.shards.blobio import S3Blobs
from rdqa.shards.packer import Packer, pack
from rdqa.shards.reader import PerFileDataset, ShardIterable, collate, iter_samples, write_per_file
from rdqa.shards.schema import field_names
from rdqa.shards.sources import kitti_samples, lerobot_samples
from rdqa.shards.upload import upload

RES = REPO_ROOT / "results" / "shards"
RAW = RES / "throughput_raw.jsonl"
MB = 1 << 20
SIZES = {"kitti": {"small": 16, "medium": 128, "large": 512}, "lerobot": {"small": 4, "medium": 16, "large": 64}}
BATCH = {"kitti": 8, "lerobot": 64}
WORKERS = [0, 1, 2, 4, 8]
KITTI_DRIVES = {"2011_09_26_drive_0009_sync": "train", "2011_09_26_drive_0023_sync": "train"}
LEROBOT_EPISODES = 100


def loc(a, storage: str, ds: str, layout: str, size: str | None) -> str:
    rel = f"{ds}/perfile" if layout == "perfile" else f"{ds}/{size}/{layout}"
    return f"s3://{a.bucket}/study/{rel}" if storage == "s3" else str(a.work / "study" / rel)


# --------------------------------------------------------------------------- prep
def phase_prep(a) -> None:
    s, params = get_settings(), load_params()
    info = {"kitti": {"drives": sorted(KITTI_DRIVES)}, "lerobot": {"episodes": LEROBOT_EPISODES}}
    for ds in ("kitti", "lerobot"):
        packers = []
        for size, mb in SIZES[ds].items():
            for fmt in ("wds", "parquet"):
                packers.append(Packer(a.work / "study" / ds / size / fmt, ds, f"study-{size}", 1, fmt,
                                      field_names(ds, 1), int(mb * MB), int(min(mb, 32) * MB // 4)))
        lin: dict = {}
        src = (kitti_samples(s.kitti_root, KITTI_DRIVES, lin, params["kitti"]["ref"], None, params["qc"]["image"])
               if ds == "kitti" else lerobot_samples(s.lerobot_root, lin, LEROBOT_EPISODES))
        ms = pack(src, packers, {"study_subset": True})
        info[ds]["variants"] = {f"{p.version.split('-')[1]}/{m['format']}": {
            "target_mb": p.target / MB, "shards": m["num_shards"], "bytes": m["bytes"], "samples": m["num_samples"],
            "units": sum(x.get("row_groups") or 1 for x in m["shards"])} for p, m in zip(packers, ms)}
        pf = write_per_file(iter_samples(a.work / "study" / ds / "medium" / "wds"), a.work / "study" / ds / "perfile")
        info[ds]["perfile"] = pf
        print(ds, json.dumps(info[ds])[:600])
    # upload
    t_up = {}
    for ds in ("kitti", "lerobot"):
        for size in SIZES[ds]:
            for fmt in ("wds", "parquet"):
                r = upload(a.work / "study" / ds / size / fmt, loc(a, "s3", ds, fmt, size))
                t_up[f"{ds}/{size}/{fmt}"] = r["seconds"]
        root = a.work / "study" / ds / "perfile"
        dst = S3Blobs(loc(a, "s3", ds, "perfile", None))
        dst.ensure_bucket()
        files = sorted(p for p in root.rglob("*") if p.is_file())
        t0 = time.perf_counter()
        with ThreadPoolExecutor(32) as ex:
            list(ex.map(lambda p, d=dst, r=root: d.put_file(str(p.relative_to(r)), p), files))
        t_up[f"{ds}/perfile"] = round(time.perf_counter() - t0, 2)
    info["upload_seconds"] = t_up
    info["environment"] = environment()
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "study_prep.json").write_text(json.dumps(info, indent=1) + "\n")


def environment() -> dict:
    import torch

    cpu = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                if ln.startswith("model name")), None)
    mem = next((int(ln.split()[1]) // 1024 for ln in Path("/proc/meminfo").read_text().splitlines()
                if ln.startswith("MemTotal")), None)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "mem_mb": mem, "kernel": platform.release(),
            "python": platform.python_version(), "torch": torch.__version__, "gpu": gpu,
            "minio": "pgsty/minio:RELEASE.2026-08-04T00-00-00Z, single node, Docker on the same WSL2 VM"}


# --------------------------------------------------------------------------- measurement
def make_dataset(a, cfg: dict):
    where = loc(a, cfg["storage"], cfg["dataset"], cfg["layout"], cfg.get("size"))
    if cfg["layout"] == "perfile":
        return PerFileDataset(where)
    return ShardIterable(where, shuffle_shards=cfg.get("buffer", 0) > 0, buffer=cfg.get("buffer", 0),
                         seed=max(cfg.get("rep", 0), 0))


class TinyNet:
    def __init__(self, dev):
        import torch

        self.torch = torch
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, stride=2), torch.nn.ReLU(), torch.nn.Conv2d(16, 32, 3, stride=2),
            torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(32, 1)).to(dev)
        self.opt = torch.optim.SGD(self.net.parameters(), lr=1e-3)
        self.scaler = torch.amp.GradScaler("cuda")
        self.dev = dev

    def step(self, img_u8, non_blocking: bool, amp: bool) -> None:
        torch = self.torch
        x = img_u8.to(self.dev, non_blocking=non_blocking).permute(0, 3, 1, 2).float().div_(255)
        x = torch.nn.functional.avg_pool2d(x, 2)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = self.net(x).float().pow(2).mean()
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward() if amp else loss.backward()
        if amp:
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            self.opt.step()


def run_once(a, cfg: dict, model: TinyNet | None = None) -> dict:
    import torch

    ds = make_dataset(a, cfg)
    w = cfg["workers"]
    shuffle = cfg["layout"] == "perfile" and cfg.get("buffer", 0) > 0
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH[cfg["dataset"]], num_workers=w, collate_fn=collate,
                                     pin_memory=cfg.get("pin", False), shuffle=shuffle,
                                     prefetch_factor=2 if w else None, persistent_workers=False,
                                     generator=torch.Generator().manual_seed(max(cfg.get("rep", 0), 0)) if shuffle else None)
    n = nbytes = 0
    keys: list[list[str]] = []
    t0 = time.perf_counter()
    first = None
    for b in dl:
        if first is None:
            first = time.perf_counter() - t0
        n += len(b["__key__"])
        nbytes += int(sum(b["__bytes__"]))
        keys.append(b["__key__"])
        if model is not None:
            model.step(b["image.png"], non_blocking=cfg.get("pin", False), amp=cfg.get("amp", False))
    if model is not None:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"samples": n, "payload_bytes": nbytes, "seconds": round(dt, 4), "first_batch_s": round(first or 0, 4),
            "samples_per_s": round(n / dt, 2), "MB_per_s": round(nbytes / MB / dt, 2), **mixing(keys)}


def mixing(batches: list[list[str]]) -> dict:
    """How shuffled the stream is: share of adjacent in-batch pairs from the same group (drive/episode),
    and Spearman correlation between emission order and the natural (sorted key) order."""
    same = pairs = 0
    flat = []
    for b in batches:
        g = [k.split("/")[1] for k in b]
        same += sum(x == y for x, y in zip(g, g[1:]))
        pairs += max(0, len(g) - 1)
        flat += b
    rank = {k: i for i, k in enumerate(sorted(flat))}
    pos = np.array([rank[k] for k in flat], dtype=np.float64)
    rho = float(np.corrcoef(np.arange(len(pos)), pos)[0, 1]) if len(pos) > 2 else float("nan")
    return {"same_group_adjacent": round(same / max(1, pairs), 4), "order_spearman": round(rho, 4)}


def cfg_id(cfg: dict) -> str:
    return json.dumps({k: cfg[k] for k in sorted(cfg)}, sort_keys=True)


def done_ids() -> set[str]:
    if not RAW.exists():
        return set()
    return {cfg_id(json.loads(ln)["config"]) for ln in RAW.read_text().splitlines() if ln.strip()}


def measure(a, base: dict, model=None) -> None:
    """Warm-up once (untimed), then --reps timed runs of ``base``."""
    done = done_ids()
    todo = [dict(base, rep=r) for r in range(a.reps) if cfg_id(dict(base, rep=r)) not in done]
    if not todo:
        return
    run_once(a, dict(base, rep=-1), model)
    with open(RAW, "a") as f:
        for cfg in todo:
            r = run_once(a, cfg, model)
            f.write(json.dumps({"config": cfg, **r, "load1": round(os.getloadavg()[0], 2)}) + "\n")
            f.flush()
            print(cfg_id(cfg), r["samples_per_s"], r["MB_per_s"], flush=True)


def phase_grid(a) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    for storage in a.storage:
        for ds in ("kitti", "lerobot"):
            layouts = [(f, sz) for f in ("wds", "parquet") for sz in SIZES[ds]] + [("perfile", None)]
            for layout, size in layouts:
                for w in WORKERS:
                    base = {"study": "grid", "storage": storage, "dataset": ds, "layout": layout, "workers": w}
                    if size:
                        base["size"] = size
                    measure(a, base)


def phase_shuffle(a) -> None:
    bufs = {"kitti": [0, 8, 32, 128], "lerobot": [0, 100, 1000, 5000]}
    for ds in ("kitti", "lerobot"):
        for layout in ("wds", "parquet"):
            for b in bufs[ds]:
                measure(a, {"study": "shuffle", "storage": "local", "dataset": ds, "layout": layout,
                            "size": "medium", "workers": 4, "buffer": b})
        for b in (0, 1):  # per-file: sequential vs a full random permutation (RandomSampler)
            measure(a, {"study": "shuffle", "storage": "local", "dataset": ds, "layout": "perfile", "workers": 4,
                        "buffer": b})


def gpu_free_mb() -> tuple[int | None, int | None]:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    if r.returncode:
        return None, None
    used, total = (int(x) for x in r.stdout.strip().splitlines()[0].split(","))
    return used, total


def phase_gpu(a) -> None:
    import torch

    used, total = gpu_free_mb()
    note = {"gpu_memory_used_mb_before": used, "gpu_memory_total_mb": total}
    if not torch.cuda.is_available() or used is None or used > a.gpu_busy_mb:
        note["skipped"] = f"GPU unavailable or busy (> {a.gpu_busy_mb} MB already used by other processes)"
        (RES / "gpu_note.json").write_text(json.dumps(note, indent=1) + "\n")
        print(note)
        return
    model = TinyNet("cuda")
    base = {"study": "gpu", "storage": "local", "dataset": "kitti", "layout": "wds", "size": "medium", "workers": 4}
    measure(a, dict(base, mode="cpu_only", pin=False))
    for pin in (False, True):
        for amp in (False, True):
            measure(a, dict(base, mode="gpu_step", pin=pin, amp=amp), model)
    note["peak_gpu_memory_allocated_mb_this_process"] = round(torch.cuda.max_memory_allocated() / MB, 1)
    note["gpu_memory_used_mb_after"] = gpu_free_mb()[0]
    (RES / "gpu_note.json").write_text(json.dumps(note, indent=1) + "\n")


def phase_cleanup(a) -> None:
    for ds in ("kitti", "lerobot"):
        for layout, sizes in (("wds", SIZES[ds]), ("parquet", SIZES[ds]), ("perfile", [None])):
            for size in sizes:
                S3Blobs(loc(a, "s3", ds, layout, size)).delete_prefix()
    shutil.rmtree(a.work / "study", ignore_errors=True)


def phase_summary(a) -> None:
    import subprocess as sp

    sp.run(["python", str(REPO_ROOT / "scripts" / "shards_study_report.py")], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="+", default=["prep", "grid", "shuffle", "gpu", "summary"])
    ap.add_argument("--work", type=Path, default=Path("~/work/rdqa-shards").expanduser())
    ap.add_argument("--bucket", default="rdqa-shards")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--storage", nargs="+", default=["local", "s3"])
    ap.add_argument("--gpu-busy-mb", type=int, default=1000)
    a = ap.parse_args()
    for p in a.phase:
        t0 = time.perf_counter()
        globals()[f"phase_{p}"](a)
        print(f"phase {p}: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
