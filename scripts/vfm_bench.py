"""Latency / throughput of the exported detector vs batch size.

model:   ONNX Runtime session only, preprocessed eval frames, one call per batch
service: the FastAPI service (uvicorn, one worker) with server-side batching up to max_batch,
         hit by ``--concurrency`` concurrent HTTP clients posting the eval JPEGs

python scripts/vfm_bench.py --onnx data/models/vfm/dinov2-lora-auto.onnx --provider cpu --mode model service
(for --provider cuda, source scripts/ort_gpu_env.sh first)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from rdqa.config import get_settings
from rdqa.utils import read_json, write_json
from rdqa.vfm.data import image_path, load_rgb
from rdqa.vfm.dinodet import preprocess
from rdqa.vfm.serve import OrtRunner


def pct(a, q):
    return round(float(np.percentile(a, q)), 2)


def bench_model(runner: OrtRunner, inputs: list[np.ndarray], batches: list[int], iters: int, warmup: int) -> list:
    rows = []
    for b in batches:
        xs = [np.stack([inputs[(i * b + k) % len(inputs)] for k in range(b)]).astype(np.float32) / 255.0
              for i in range(iters + warmup)]
        lat = []
        for i, x in enumerate(xs):
            t0 = time.perf_counter()
            runner(x)
            if i >= warmup:
                lat.append(1000 * (time.perf_counter() - t0))
        lat = np.array(lat)
        rows.append({"batch": b, "iters": iters, "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95),
                     "ms_per_image_p50": round(pct(lat, 50) / b, 2),
                     "images_per_s": round(b * 1000 / float(lat.mean()), 2)})
        print(rows[-1], flush=True)
    return rows


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _client(url: str, bodies: list[bytes], n: int, concurrency: int) -> dict:
    import httpx

    lat, sizes = [], []
    idx = iter(range(2 * concurrency))  # warm-up requests

    async def worker(c: httpx.AsyncClient):
        for i in idx:
            t0 = time.perf_counter()
            r = await c.post(url + "/detect", content=bodies[i % len(bodies)],
                             headers={"content-type": "application/octet-stream"})
            r.raise_for_status()
            lat.append(1000 * (time.perf_counter() - t0))
            sizes.append(r.json()["batch_size"])

    async with httpx.AsyncClient(timeout=120) as c:
        await asyncio.gather(*[worker(c) for _ in range(concurrency)])
        lat.clear()
        sizes.clear()
        idx = iter(range(n))
        t0 = time.perf_counter()
        await asyncio.gather(*[worker(c) for _ in range(concurrency)])
        wall = time.perf_counter() - t0
    a = np.array(lat)
    return {"requests": n, "concurrency": concurrency, "p50_ms": pct(a, 50), "p95_ms": pct(a, 95),
            "images_per_s": round(n / wall, 2), "mean_server_batch": round(float(np.mean(sizes)), 2)}


def bench_service(onnx: str, provider: str, bodies: list[bytes], max_batches: list[int], n: int, concurrency: int,
                  threads: int, max_wait_ms: float) -> list:
    rows = []
    for mb in max_batches:
        port = free_port()
        env = {**os.environ, "RDQA_VFM_ONNX": onnx, "RDQA_VFM_PROVIDER": provider, "RDQA_VFM_MAX_BATCH": str(mb),
               "RDQA_VFM_MAX_WAIT_MS": str(max_wait_ms), "RDQA_VFM_THREADS": str(threads)}
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "rdqa.vfm.serve:create_app", "--factory",
                                 "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"], env=env)
        url = f"http://127.0.0.1:{port}"
        try:
            import httpx

            for _ in range(240):
                try:
                    if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                        break
                except Exception:
                    time.sleep(0.5)
            health = httpx.get(url + "/healthz").json()
            row = {"max_batch": mb, "max_wait_ms": max_wait_ms, "providers": health["providers"],
                   **asyncio.run(_client(url, bodies, n, concurrency))}
            rows.append(row)
            print(row, flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=30)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--provider", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--mode", nargs="+", default=["model", "service"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--requests", type=int, default=160)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6, help="ONNX Runtime intra-op threads (CPU)")
    ap.add_argument("--max-wait-ms", type=float, default=5.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    s = get_settings()
    ids = sorted(read_json(Path(s.data_dir) / "datasets" / "kitti_eval" / "eval_reference.json"))[:32]
    paths = [image_path(s.data_dir, f) for f in ids]
    runner = OrtRunner(args.onnx, args.provider, args.threads)
    out = {"onnx": args.onnx, "provider": args.provider, "providers": runner.providers, "input_hw": runner.input_hw,
           "intra_op_threads": args.threads, "cpu": platform.processor() or platform.machine(),
           "platform": platform.platform(), "frames": len(ids)}
    try:
        import subprocess as sp

        out["gpu"] = sp.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                            text=True).stdout.strip()
    except Exception:
        pass
    if "model" in args.mode:
        inputs = [preprocess(load_rgb(p), runner.input_hw)[0] for p in paths]
        out["model"] = bench_model(runner, inputs, args.batches, args.iters, warmup=3)
    del runner
    if "service" in args.mode:
        bodies = [p.read_bytes() for p in paths]
        out["service"] = bench_service(args.onnx, args.provider, bodies, args.batches, args.requests,
                                       args.concurrency, args.threads, args.max_wait_ms)
    write_json(args.out or (s.results_dir / "vfm" / "serve" / f"bench_{args.provider}.json"), out)


if __name__ == "__main__":
    main()
