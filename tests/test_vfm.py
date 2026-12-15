"""VFM extension: LoRA, splits, detector targets/decoding, ONNX parity, batched service, reference masks.

Everything runs on CPU with tiny randomly initialised models built from configs; no weights are downloaded.
"""

from __future__ import annotations

import io
import math
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from rdqa.gate import decide
from rdqa.vfm.data import assert_drive_disjoint, auto_labels, make_splits
from rdqa.vfm.dinodet import (
    DinoDetector,
    ExportModel,
    decode_outputs,
    det_loss,
    encode_targets,
    maxpool3,
    nms,
    postprocess,
    preprocess,
)
from rdqa.vfm.lora import LoRALinear, count_params, inject_lora, lora_state_dict, merge_lora

REPO = Path(__file__).resolve().parents[1]
CLASSES = ["car", "pedestrian", "cyclist"]


def tiny_detector(seed: int = 0) -> DinoDetector:
    from transformers import Dinov2Config, Dinov2Model

    torch.manual_seed(seed)
    cfg = Dinov2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                       patch_size=14, image_size=28)
    return DinoDetector(Dinov2Model(cfg), len(CLASSES)).eval()


# ------------------------------------------------------------------ LoRA
def test_lora_starts_as_identity_and_merges_exactly():
    torch.manual_seed(0)
    base = nn.Linear(16, 12)
    x = torch.randn(5, 16)
    ref = base(x).detach()
    lo = LoRALinear(base, r=4, alpha=8)
    assert torch.allclose(lo(x), ref)  # B = 0 at init
    with torch.no_grad():
        lo.lora_B.normal_()
    y = lo(x)
    assert not torch.allclose(y, ref)
    assert torch.allclose(lo.merged()(x), y, atol=1e-5)
    assert lo.scale == 2.0
    assert not base.weight.requires_grad and lo.lora_A.requires_grad and lo.lora_B.requires_grad


def test_inject_lora_into_dinov2_only_adapters_train_and_merge_matches():
    det = tiny_detector()
    x = torch.rand(2, 3, 28, 56)
    with torch.no_grad():
        ref = det(x)[0]
    names = inject_lora(det.backbone, ("q_proj", "v_proj"), r=2, alpha=4)
    assert len(names) == 4  # 2 blocks x (q, v)
    trainable = [n for n, p in det.backbone.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    with torch.no_grad():
        assert torch.allclose(det(x)[0], ref, atol=1e-6)
        for m in det.backbone.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.normal_(std=0.1)
        adapted = det(x)[0]
    assert len(lora_state_dict(det)) == 8
    assert merge_lora(det.backbone) == 4
    assert not any(isinstance(m, LoRALinear) for m in det.modules())
    with torch.no_grad():
        assert torch.allclose(det(x)[0], adapted, atol=1e-5)
    assert count_params(det)["total"] > 0


def test_inject_lora_fails_without_targets():
    with pytest.raises(ValueError):
        inject_lora(nn.Sequential(nn.Linear(2, 2)), ("q_proj",))


# ------------------------------------------------------------------ splits
def _ref(entries):
    return {f"{d}/{i:010d}": {"split": s, "boxes": []} for d, s, n in entries for i in range(n)}


def test_make_splits_is_drive_disjoint_and_uses_val_drive():
    ref = _ref([("drive_a", "train_pool", 3), ("drive_b", "train_pool", 2), ("drive_c", "eval", 4),
                ("drive_a", "heldout", 2), ("drive_d", "newsite", 1)])
    sp = make_splits(ref, val_drive="drive_b")
    assert {f.split("/")[0] for f in sp["train"]} == {"drive_a"}
    assert {f.split("/")[0] for f in sp["val"]} == {"drive_b"}
    assert len(sp["test"]) == 4
    with pytest.raises(ValueError, match="share drives"):
        assert_drive_disjoint({"train": ["x/1"], "test": ["x/2"]})


def test_real_splits_match_p12_eval_set():
    ref_path = REPO / "data" / "reference" / "kitti_ref_boxes.json"
    eval_path = REPO / "data" / "datasets" / "kitti_eval" / "eval_reference.json"
    if not ref_path.exists() or not eval_path.exists():
        pytest.skip("KITTI-derived data not present (not in the repository)")
    import json

    import yaml

    params = yaml.safe_load((REPO / "params.yaml").read_text())
    sp = make_splits(json.loads(ref_path.read_text()), params["dataset"]["val_drive"])
    assert sp["test"] == sorted(json.loads(eval_path.read_text()))
    drives = assert_drive_disjoint(sp)
    assert set(drives["test"]) == set(params["kitti"]["eval_drives"])


def test_auto_labels_apply_per_class_keep_scores():
    al = {"f": [{"cls": "car", "box": [0, 0, 10, 10], "score": 0.5}, {"cls": "car", "box": [0, 0, 5, 5], "score": 0.4},
                {"cls": "cyclist", "box": [0, 0, 5, 5], "score": 0.41}]}
    out = auto_labels(al, {"car": 0.45, "cyclist": 0.4}, 0.35, ["f", "g"])
    assert [d["cls"] for d in out["f"]] == ["car", "cyclist"] and out["g"] == []


# ------------------------------------------------------------------ targets, decoding, loss
def test_encode_targets_centre_ignore_and_flip():
    labels = [{"cls": "car", "box": [28, 14, 84, 42], "ignore": False},
              {"cls": "car", "box": [100, 0, 130, 20], "ignore": True}]
    t = encode_targets(labels, CLASSES, (4, 10), 14)
    assert t["heat"][0].max() == 1.0 and t["heat"][0, 2, 4] == 1.0  # centre (56, 28) -> cell (2, 4)
    assert t["heat"][1:].max() == 0.0
    assert t["neg_w"][0, 7] == 0.0 and t["neg_w"][0, 8] == 0.0
    assert t["box_w"][2, 4] > 0 and list(t["box"][:, 2, 4]) == [28, 14, 84, 42]
    tf = encode_targets(labels, CLASSES, (4, 10), 14, flip_width=140)
    assert tf["heat"][0, 2, 6] == 1.0  # mirrored centre x = 84 -> cell 6
    assert list(tf["box"][:, 2, 6]) == [56, 14, 112, 42]


def test_decode_and_postprocess_recover_a_box():
    stride, gh, gw = 14, 4, 10
    logits = torch.full((1, 3, gh, gw), -10.0)
    reg = torch.zeros(1, 4, gh, gw)
    box = [30.0, 10.0, 90.0, 40.0]  # centre (60, 25) -> cell (1, 4), cell centre (63, 21)
    logits[0, 0, 1, 4] = 3.0
    reg[0, :, 1, 4] = torch.tensor([(60 - 63) / stride, (25 - 21) / stride, math.log(60 / stride),
                                    math.log(30 / stride)])
    heat, boxes = decode_outputs(logits, reg, stride)
    dets = postprocess(heat[0].numpy(), boxes[0].numpy(), CLASSES, score_thr=0.5)
    assert len(dets) == 1 and dets[0]["cls"] == "car"
    assert np.allclose(dets[0]["box"], box, atol=1e-3)
    assert abs(dets[0]["score"] - 1 / (1 + math.exp(-3))) < 1e-5


def test_peak_picking_and_nms():
    h = np.zeros((1, 3, 3), np.float32)
    h[0, 1, 1], h[0, 1, 2] = 0.9, 0.8
    pk = np.where(h >= maxpool3(h), h, 0)
    assert pk[0, 1, 1] == pytest.approx(0.9) and pk[0, 1, 2] == 0
    b = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], float)
    assert nms(b, np.array([0.9, 0.8, 0.7]), 0.5) == [0, 2]


def test_preprocess_pads_without_resizing_kitti_and_downscales_large():
    x, s = preprocess(np.full((375, 1242, 3), 7, np.uint8), (378, 1246))
    assert s == 1.0 and x.shape == (3, 378, 1246) and x[:, 375:, :].max() == 0 and x[:, :375, :1242].min() == 7
    x, s = preprocess(np.zeros((750, 2484, 3), np.uint8), (378, 1246))
    assert s == pytest.approx(0.5016, abs=1e-3)


def test_det_loss_decreases_on_a_tiny_model():
    det = tiny_detector()
    inject_lora(det.backbone, ("q_proj", "v_proj"), 2, 4)
    for p in det.head.parameters():
        p.requires_grad_(True)
    x = torch.rand(2, 3, 28, 56)
    t = encode_targets([{"cls": "car", "box": [10, 5, 40, 25], "ignore": False}], CLASSES, (2, 4), 14)
    tt = {k: torch.from_numpy(np.stack([v, v])) for k, v in t.items()}
    opt = torch.optim.Adam([p for p in det.parameters() if p.requires_grad], lr=1e-2)
    det.train()
    losses = []
    for _ in range(30):
        loss, parts = det_loss(*det(x), tt, 14)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert np.isfinite(losses).all() and losses[-1] < 0.5 * losses[0]
    assert set(parts) == {"cls", "box"}


# ------------------------------------------------------------------ ONNX
def _export_tiny(tmp_path: Path) -> Path:
    from rdqa.vfm.export import export_detector

    return export_detector(tiny_detector(), tmp_path / "tiny.onnx", (28, 56), classes=CLASSES)


def test_onnx_export_matches_pytorch_with_dynamic_batch(tmp_path):
    from rdqa.vfm.export import detector_parity

    path = _export_tiny(tmp_path)
    det = tiny_detector()
    rng = np.random.default_rng(0)
    inputs = [rng.integers(0, 255, (3, 28, 56), dtype=np.uint8) for _ in range(4)]
    r1 = detector_parity(det, path, inputs, CLASSES, 1e-4, 1e-4)
    r2 = detector_parity(det, path, inputs, CLASSES, 1e-4, 1e-4, batch=2)
    assert r1["pass"] and r2["pass"] and r1["heat_max_abs"] < 1e-4 and r2["same_detection_count"]
    import onnxruntime as ort

    meta = ort.InferenceSession(str(path)).get_modelmeta().custom_metadata_map
    assert meta["classes"] == "car,pedestrian,cyclist" and meta["stride"] == "14"


def test_export_model_outputs_are_heat_and_pixel_boxes():
    em = ExportModel(tiny_detector())
    heat, boxes = em(torch.rand(1, 3, 28, 56))
    assert heat.shape == (1, 3, 2, 4) and boxes.shape == (1, 4, 2, 4)
    assert float(heat.min()) >= 0 and float(heat.max()) <= 1
    assert bool((boxes[:, 2] > boxes[:, 0]).all())


# ------------------------------------------------------------------ batched service
def _png(h=20, w=50) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_service_batches_concurrent_requests(tmp_path):
    from fastapi.testclient import TestClient

    from rdqa.vfm.serve import create_app

    app = create_app(str(_export_tiny(tmp_path)), "cpu", max_batch=4, max_wait_ms=200, intra_op_threads=1,
                     score_thr=0.0)
    body = _png()
    with TestClient(app) as client:
        h = client.get("/healthz").json()
        assert h["input_hw"] == [28, 56] and h["classes"] == CLASSES and h["max_batch"] == 4
        results = []

        def call():
            results.append(client.post("/detect", content=body))

        threads = [threading.Thread(target=call) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert all(r.status_code == 200 for r in results)
        js = [r.json() for r in results]
        assert max(j["batch_size"] for j in js) > 1
        assert all(j["batch_size"] <= 4 for j in js)
        for d in (d for j in js for d in j["detections"]):
            assert 0 <= d["box"][0] <= d["box"][2] <= 50 and 0 <= d["box"][1] <= d["box"][3] <= 20
        assert client.get("/healthz").json()["images"] == 8
        assert client.post("/detect", content=b"not an image").status_code == 400


def test_dynamic_batcher_respects_max_batch():
    import asyncio

    from rdqa.vfm.serve import DynamicBatcher

    seen = []

    def fn(x):
        seen.append(len(x))
        return x[:, :1], x[:, :1]

    async def main():
        b = DynamicBatcher(fn, max_batch=3, max_wait_ms=50)
        await b.start()
        outs = await asyncio.gather(*[b.submit(np.full((1, 2, 2), i, np.uint8)) for i in range(7)])
        await b.stop()
        return outs

    outs = asyncio.run(main())
    assert sum(seen) == 7 and max(seen) <= 3
    assert [int(round(o[0][0, 0, 0] * 255)) for o in outs] == list(range(7))  # each caller gets its own row


# ------------------------------------------------------------------ reference masks, SAM helpers, gate
def test_points_in_box_respects_yaw_and_ground_margin():
    from rdqa.vfm.refmask import points_in_box

    pts = np.array([[10.0, 0.0, 0.5], [10.0, 0.0, 0.05], [10.0, 1.5, 0.5], [11.9, 0.0, 0.5]])
    m = points_in_box(pts, 10.0, 0.0, 0.0, 0.0, 4.0, 2.0, 1.5, ground_margin=0.15)
    assert m.tolist() == [True, False, False, True]
    m90 = points_in_box(pts, 10.0, 0.0, 0.0, math.pi / 2, 4.0, 2.0, 1.5, ground_margin=0.15)
    assert m90.tolist() == [True, False, True, False]  # length now along y


def test_hull_mask_and_mask_box():
    from rdqa.vfm.refmask import hull_mask, mask_box

    m = hull_mask(np.array([[2, 2], [8, 2], [8, 6], [2, 6], [5, 4]], float), (10, 12))
    assert m[4, 5] and not m[0, 0] and mask_box(m) == [2.0, 2.0, 9.0, 7.0]
    assert not hull_mask(np.zeros((2, 2)), (5, 5)).any() and mask_box(np.zeros((3, 3), bool)) is None


def test_sam_box_scaling_upscaling_iou_and_loss():
    from rdqa.vfm.sam_ft import jitter, mask_iou, scale_boxes, seg_loss, upscale_logits

    b = scale_boxes(np.array([[0, 0, 1242, 375]]), (375, 1242))
    assert np.allclose(b, [[0, 0, 1024, 309]], atol=0.5)
    up = upscale_logits(torch.zeros(2, 1, 256, 256), (375, 1242))
    assert up.shape == (2, 375, 1242)
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert mask_iou(a, a) == 1.0 and mask_iou(a, ~a) == 0.0
    gt = torch.zeros(1, 8, 8)
    gt[0, 2:6, 2:6] = 1
    good, _ = seg_loss(gt * 20 - 10, gt, torch.tensor([1.0]))
    bad, parts = seg_loss(-(gt * 20 - 10), gt, torch.tensor([1.0]))
    assert float(good) < float(bad) and set(parts) == {"focal", "dice", "iou_mse"}
    rng = np.random.default_rng(0)
    for _ in range(50):
        j = jitter([100, 100, 200, 150], 0.05, rng, (375, 1242))
        assert abs(j[0] - 100) <= 5 + 1e-9 and abs(j[3] - 150) <= 2.5 + 1e-9


def test_gate_decide_reports_metric_name():
    d = decide(0.70, 0.75, 0.02, parity_ok=True, metric="mask mIoU")
    assert d["promote"] and d["reasons"][0].startswith("mask mIoU 0.7500")
    assert not decide(0.556, 0.40, 0.02, parity_ok=True)["promote"]
    assert not decide(0.5, 0.6, 0.02, parity_ok=False)["promote"]


def test_batcher_survives_a_bad_batch():
    """Errors (here: mismatched shapes that cannot be stacked) go to the waiting requests; the batcher keeps running."""
    import asyncio

    from rdqa.vfm.serve import DynamicBatcher

    async def main():
        b = DynamicBatcher(lambda x: (x, x), max_batch=2, max_wait_ms=50)
        await b.start()
        bad = await asyncio.gather(b.submit(np.zeros((1, 2, 2), np.uint8)), b.submit(np.zeros((1, 3, 3), np.uint8)),
                                   return_exceptions=True)
        good = await asyncio.wait_for(b.submit(np.zeros((1, 2, 2), np.uint8)), 5)
        await b.stop()
        return bad, good

    bad, good = asyncio.run(main())
    assert all(isinstance(e, ValueError) for e in bad)
    assert good[0].shape == (1, 2, 2)
