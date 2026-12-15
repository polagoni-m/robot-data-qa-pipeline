"""Batched FastAPI inference service for the exported DINOv2 detector (ONNX Runtime).

Requests (raw JPEG/PNG bytes) are decoded and pre-processed in worker threads, then queued. One batcher
task takes up to ``max_batch`` queued images, waiting at most ``max_wait_ms`` after the first one, and runs
them as one ONNX Runtime call on a single inference thread. Under load the queue fills while the previous
batch runs, so batches form without adding much wait.

    RDQA_VFM_ONNX=data/models/vfm/dinov2-lora-auto.onnx RDQA_VFM_PROVIDER=cpu RDQA_VFM_MAX_BATCH=8 \
        uvicorn rdqa.vfm.serve:create_app --factory --port 18090
"""

from __future__ import annotations

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request

from .dinodet import postprocess, preprocess


class OrtRunner:
    def __init__(self, path: str, provider: str = "cpu", intra_op_threads: int = 0):
        import onnxruntime as ort

        so = ort.SessionOptions()
        if intra_op_threads:
            so.intra_op_num_threads = intra_op_threads
        providers = ["CPUExecutionProvider"]
        if provider == "cuda":
            providers.insert(0, "CUDAExecutionProvider")
        self.sess = ort.InferenceSession(str(path), so, providers=providers)
        self.providers = self.sess.get_providers()
        if provider == "cuda" and "CUDAExecutionProvider" not in self.providers:
            raise RuntimeError(f"CUDA execution provider not available (got {self.providers})")
        shape = self.sess.get_inputs()[0].shape
        self.input_hw = (int(shape[2]), int(shape[3]))
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.classes = meta.get("classes", "car,pedestrian,cyclist").split(",")

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        heat, boxes = self.sess.run(None, {"images": x})
        return heat, boxes


class DynamicBatcher:
    def __init__(self, fn, max_batch: int = 8, max_wait_ms: float = 5.0):
        self.fn = fn
        self.max_batch = max(1, int(max_batch))
        self.max_wait = max_wait_ms / 1000.0
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")
        self.queue: asyncio.Queue | None = None
        self.task: asyncio.Task | None = None
        self.batches = 0
        self.images = 0

    async def start(self) -> None:
        self.queue = asyncio.Queue()
        self.task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        self.pool.shutdown(wait=False)

    async def submit(self, x: np.ndarray):
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((x, fut, time.perf_counter()))
        return await fut

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.queue.get()]
            deadline = loop.time() + self.max_wait
            while len(batch) < self.max_batch:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), remaining))
                except TimeoutError:
                    break
            t0 = time.perf_counter()
            try:
                xs = np.stack([b[0] for b in batch]).astype(np.float32) / 255.0
                heat, boxes = await loop.run_in_executor(self.pool, self.fn, xs)
            except Exception as e:  # deliver the error to every waiting request
                for _, fut, _ in batch:
                    if not fut.done():
                        fut.set_exception(e)
                continue
            infer_ms = 1000 * (time.perf_counter() - t0)
            self.batches += 1
            self.images += len(batch)
            for k, (_, fut, tq) in enumerate(batch):
                if not fut.done():
                    fut.set_result((heat[k], boxes[k], {"batch_size": len(batch), "queue_ms": 1000 * (t0 - tq),
                                                        "infer_ms": infer_ms}))


def _decode(body: bytes) -> np.ndarray:
    import cv2

    img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a decodable image")
    return img[:, :, ::-1]


def create_app(model_path: str | None = None, provider: str | None = None, max_batch: int | None = None,
               max_wait_ms: float | None = None, intra_op_threads: int | None = None,
               score_thr: float = 0.3, nms_iou: float = 0.5, max_det: int = 100) -> FastAPI:
    model_path = model_path or os.environ.get("RDQA_VFM_ONNX", "data/models/vfm/dinov2-lora-auto.onnx")
    provider = provider or os.environ.get("RDQA_VFM_PROVIDER", "cpu")
    max_batch = max_batch or int(os.environ.get("RDQA_VFM_MAX_BATCH", "8"))
    max_wait_ms = float(os.environ.get("RDQA_VFM_MAX_WAIT_MS", "5")) if max_wait_ms is None else max_wait_ms
    threads = int(os.environ.get("RDQA_VFM_THREADS", "0")) if intra_op_threads is None else intra_op_threads
    score_thr = float(os.environ.get("RDQA_VFM_SCORE_THR", score_thr))
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runner = OrtRunner(model_path, provider, threads)
        batcher = DynamicBatcher(runner, max_batch, max_wait_ms)
        await batcher.start()
        state.update(runner=runner, batcher=batcher)
        yield
        await batcher.stop()

    app = FastAPI(title="rdqa VFM detector", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz():
        r, b = state["runner"], state["batcher"]
        return {"status": "ok", "providers": r.providers, "input_hw": list(r.input_hw), "classes": r.classes,
                "max_batch": b.max_batch, "max_wait_ms": b.max_wait * 1000, "batches": b.batches, "images": b.images}

    @app.post("/detect")
    async def detect(request: Request):
        t0 = time.perf_counter()
        body = await request.body()
        r = state["runner"]
        loop = asyncio.get_running_loop()
        try:
            rgb = await loop.run_in_executor(None, _decode, body)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        x, scale = preprocess(rgb, r.input_hw)
        heat, boxes, info = await state["batcher"].submit(x)
        dets = postprocess(heat, boxes, r.classes, score_thr, nms_iou, max_det, scale, (rgb.shape[1], rgb.shape[0]))
        return {"detections": dets, **{k: round(v, 3) if isinstance(v, float) else v for k, v in info.items()},
                "total_ms": round(1000 * (time.perf_counter() - t0), 3)}

    return app
