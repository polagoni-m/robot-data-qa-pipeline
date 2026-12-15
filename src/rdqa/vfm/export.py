"""ONNX export and PyTorch-vs-ONNX Runtime parity for the DINOv2 detector and the SAM mask decoder."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .dinodet import DinoDetector, ExportModel, postprocess


def export_detector(det: DinoDetector, path: str | Path, input_hw: tuple[int, int], opset: int = 17,
                    classes: list[str] | None = None) -> Path:
    """ONNX graph: images [batch, 3, H, W] float RGB in [0, 1] -> heat [batch, nc, H/14, W/14],
    boxes [batch, 4, H/14, W/14] (x1 y1 x2 y2, input pixels). Class names go into the model metadata."""
    import onnx

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    em = ExportModel(det.cpu().eval()).eval()
    x = torch.rand(1, 3, *input_hw)
    with torch.no_grad():
        torch.onnx.export(em, (x,), str(path), input_names=["images"], output_names=["heat", "boxes"],
                          dynamic_axes={"images": {0: "batch"}, "heat": {0: "batch"}, "boxes": {0: "batch"}},
                          opset_version=opset, dynamo=False)
    m = onnx.load(str(path))
    meta = {"classes": ",".join(classes or [str(i) for i in range(det.num_classes)]), "stride": str(det.stride),
            "input": "RGB float [0,1], zero-padded bottom/right to the input size"}
    for k, val in meta.items():
        m.metadata_props.add(key=k, value=val)
    onnx.save(m, str(path))
    onnx.checker.check_model(str(path))
    return path


def _allclose(a: np.ndarray, b: np.ndarray, atol: float, rtol: float) -> bool:
    return bool(np.all(np.abs(a - b) <= atol + rtol * np.abs(a)))


def detector_parity(det: DinoDetector, onnx_path: str | Path, inputs: list[np.ndarray], classes: list[str],
                    atol: float = 1e-3, rtol: float = 1e-3, pp: dict | None = None, batch: int = 1) -> dict:
    """inputs: preprocessed uint8 [3, H, W] arrays. Compares raw outputs (heat, boxes) and final detections."""
    import onnxruntime as ort

    pp = pp or {"score_thr": 0.05, "nms_iou": 0.5, "max_det": 100}
    det = det.cpu().eval()
    em = ExportModel(det).eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    res = {"heat_max_abs": 0.0, "boxes_max_abs": 0.0, "boxes_max_rel": 0.0, "pass": True,
           "det_count_pytorch": 0, "det_count_onnx": 0, "det_box_max_abs": 0.0, "det_score_max_abs": 0.0}
    tt, to = [], []
    for i in range(0, len(inputs), batch):
        x = np.stack(inputs[i : i + batch]).astype(np.float32) / 255.0
        t0 = time.perf_counter()
        with torch.inference_mode():
            ht, bt = (t.numpy() for t in em(torch.from_numpy(x)))
        t1 = time.perf_counter()
        ho, bo = sess.run(None, {"images": x})
        t2 = time.perf_counter()
        if i > 0:
            tt.append((t1 - t0) / len(x))
            to.append((t2 - t1) / len(x))
        res["heat_max_abs"] = max(res["heat_max_abs"], float(np.abs(ht - ho).max()))
        res["boxes_max_abs"] = max(res["boxes_max_abs"], float(np.abs(bt - bo).max()))
        res["boxes_max_rel"] = max(res["boxes_max_rel"], float((np.abs(bt - bo) / (np.abs(bt) + 1e-3)).max()))
        res["pass"] = res["pass"] and _allclose(ht, ho, atol, rtol) and _allclose(bt, bo, atol, rtol)
        for k in range(len(x)):
            dt = postprocess(ht[k], bt[k], classes, **pp)
            do = postprocess(ho[k], bo[k], classes, **pp)
            res["det_count_pytorch"] += len(dt)
            res["det_count_onnx"] += len(do)
            if len(dt) == len(do) and dt:
                res["det_box_max_abs"] = max(res["det_box_max_abs"], float(np.abs(
                    np.array([d["box"] for d in dt]) - np.array([d["box"] for d in do])).max()))
                res["det_score_max_abs"] = max(res["det_score_max_abs"], float(np.abs(
                    np.array([d["score"] for d in dt]) - np.array([d["score"] for d in do])).max()))
    res.update({"images": len(inputs), "batch": batch, "atol": atol, "rtol": rtol,
                "rule": "|pytorch - onnxruntime| <= atol + rtol * |pytorch| on heat and boxes",
                "cpu_ms_per_image_pytorch_median": round(1000 * float(np.median(tt)), 2) if tt else None,
                "cpu_ms_per_image_onnxruntime_median": round(1000 * float(np.median(to)), 2) if to else None,
                "same_detection_count": res["det_count_pytorch"] == res["det_count_onnx"]})
    return res


class SamDecoderGraph(torch.nn.Module):
    """image_embeddings [1, 256, 64, 64] + boxes [1, N, 4] (1024-scale) -> low-res mask logits, IoU predictions."""

    def __init__(self, sam):
        super().__init__()
        self.sam = sam

    def forward(self, image_embeddings: torch.Tensor, boxes: torch.Tensor):
        o = self.sam(image_embeddings=image_embeddings, input_boxes=boxes, multimask_output=False)
        return o.pred_masks, o.iou_scores


def export_sam_decoder(sam, path: str | Path, opset: int = 17) -> Path:
    import onnx

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = SamDecoderGraph(sam.cpu().eval()).eval()
    emb = torch.randn(1, 256, 64, 64)
    boxes = torch.tensor([[[100.0, 100.0, 300.0, 250.0], [400.0, 120.0, 520.0, 200.0]]])
    with torch.no_grad():
        torch.onnx.export(g, (emb, boxes), str(path), input_names=["image_embeddings", "boxes"],
                          output_names=["mask_logits", "iou_pred"],
                          dynamic_axes={"boxes": {1: "num_boxes"}, "mask_logits": {1: "num_boxes"},
                                        "iou_pred": {1: "num_boxes"}},
                          opset_version=opset, dynamo=False)
    onnx.checker.check_model(str(path))
    return path


def sam_parity(sam, onnx_path: str | Path, samples: list[tuple[torch.Tensor, np.ndarray]], atol: float = 1e-3,
               rtol: float = 1e-3) -> dict:
    """samples: (image embedding [1,256,64,64], boxes [N,4] already 1024-scaled)."""
    import onnxruntime as ort

    g = SamDecoderGraph(sam.cpu().eval()).eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    res = {"mask_logits_max_abs": 0.0, "iou_pred_max_abs": 0.0, "binary_mask_pixel_disagreement": 0.0, "pass": True}
    flips, pixels = 0, 0
    for emb, boxes in samples:
        b = torch.from_numpy(boxes.astype(np.float32))[None]
        with torch.inference_mode():
            mt, it = (t.numpy() for t in g(emb.cpu(), b))
        mo, io = sess.run(None, {"image_embeddings": emb.cpu().numpy(), "boxes": b.numpy()})
        res["mask_logits_max_abs"] = max(res["mask_logits_max_abs"], float(np.abs(mt - mo).max()))
        res["iou_pred_max_abs"] = max(res["iou_pred_max_abs"], float(np.abs(it - io).max()))
        res["pass"] = res["pass"] and _allclose(mt, mo, atol, rtol) and _allclose(it, io, atol, rtol)
        flips += int(((mt > 0) != (mo > 0)).sum())
        pixels += mt.size
    res["binary_mask_pixel_disagreement"] = flips / max(pixels, 1)
    res.update({"samples": len(samples), "atol": atol, "rtol": rtol})
    return res
