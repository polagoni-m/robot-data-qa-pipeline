"""DINOv2 dense detector: ViT patch tokens -> one 1x1 conv (a linear map per patch), CenterNet-style.

Per 14x14 patch the head predicts 3 class-centre logits and 4 box terms (dx, dy, log w, log h in patch
units). With a frozen backbone this is a linear probe of the patch tokens; with LoRA adapters in the
attention projections the same head sits on adapted tokens. The heat map and boxes are decoded inside
the exported graph; peak picking (3x3 local max), thresholding and NMS are in ``postprocess`` here and
in the C++ ROS 2 node.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_backbone(name_or_config):
    from transformers import Dinov2Config, Dinov2Model

    if isinstance(name_or_config, Dinov2Config):
        return Dinov2Model(name_or_config)
    # use_kernels=False: plain PyTorch layers only (no Hub kernel downloads when switching to train mode)
    return Dinov2Model.from_pretrained(name_or_config, attn_implementation="sdpa", use_kernels=False)


class DinoDetector(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.stride = int(backbone.config.patch_size)
        self.num_classes = num_classes
        self.head = nn.Conv2d(backbone.config.hidden_size, num_classes + 4, kernel_size=1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.constant_(self.head.bias, 0.0)
        with torch.no_grad():
            self.head.bias[:num_classes] = -math.log((1 - 0.01) / 0.01)  # prior 0.01 per cell
            self.head.bias[num_classes + 2 :] = math.log(2.0)  # initial box 2x2 patches
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 3, H, W] RGB in [0, 1], H and W multiples of the patch size -> [B, C, H/14, W/14]."""
        gh, gw = x.shape[-2] // self.stride, x.shape[-1] // self.stride
        tok = self.backbone(pixel_values=(x - self.mean) / self.std).last_hidden_state[:, 1:]
        return tok.transpose(1, 2).unflatten(2, (gh, gw))

    def head_forward(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        o = self.head(f)
        return o[:, : self.num_classes], o[:, self.num_classes :]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head_forward(self.features(x))


def decode_outputs(logits: torch.Tensor, reg: torch.Tensor, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    """-> heat [B, nc, gh, gw] in [0, 1], boxes [B, 4, gh, gw] as x1 y1 x2 y2 in input pixels."""
    gh, gw = logits.shape[-2:]
    ys = (torch.arange(gh, device=reg.device, dtype=reg.dtype) + 0.5).view(gh, 1) * stride
    xs = (torch.arange(gw, device=reg.device, dtype=reg.dtype) + 0.5).view(1, gw) * stride
    cx = xs + reg[:, 0] * stride
    cy = ys + reg[:, 1] * stride
    w = torch.exp(reg[:, 2].clamp(max=6.0)) * stride
    h = torch.exp(reg[:, 3].clamp(max=6.0)) * stride
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)
    return logits.sigmoid(), boxes


class ExportModel(nn.Module):
    """Graph that is exported to ONNX: images [B, 3, H, W] float in [0, 1] -> (heat, boxes)."""

    def __init__(self, det: DinoDetector):
        super().__init__()
        self.det = det

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return decode_outputs(*self.det(images), self.det.stride)


# ---------------------------------------------------------------- pre / post-processing (numpy)
def preprocess(rgb: np.ndarray, input_hw: tuple[int, int]) -> tuple[np.ndarray, float]:
    """uint8 HxWx3 RGB -> uint8 [3, H_in, W_in], downscaled only if needed, zero-padded bottom/right."""
    import cv2

    H, W = input_hw
    h, w = rgb.shape[:2]
    s = min(1.0, H / h, W / w)
    if s < 1.0:
        rgb = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((3, H, W), dtype=np.uint8)
    out[:, : rgb.shape[0], : rgb.shape[1]] = rgb.transpose(2, 0, 1)
    return out, s


def maxpool3(heat: np.ndarray) -> np.ndarray:
    p = np.pad(heat, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    win = np.lib.stride_tricks.sliding_window_view(p, (3, 3), axis=(1, 2))
    return win.max(axis=(-1, -2))


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        ious = box_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious < iou_thr]
    return keep


def postprocess(heat: np.ndarray, boxes: np.ndarray, classes: list[str], score_thr: float = 0.05,
                nms_iou: float = 0.5, max_det: int = 100, scale: float = 1.0,
                image_wh: tuple[int, int] | None = None) -> list[dict]:
    """heat [nc, gh, gw], boxes [4, gh, gw] (one image) -> [{"cls", "box", "score"}] in original pixels."""
    pk = np.where(heat >= maxpool3(heat), heat, 0.0)
    c, i, j = np.nonzero(pk > score_thr)
    if len(c) == 0:
        return []
    s = pk[c, i, j]
    b = boxes[:, i, j].T.astype(np.float64) / scale
    if image_wh is not None:
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, image_wh[0])
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, image_wh[1])
    out = []
    for k in np.unique(c):
        idx = np.nonzero(c == k)[0]
        for q in nms(b[idx], s[idx], nms_iou):
            n = idx[q]
            out.append({"cls": classes[int(k)], "box": [float(v) for v in b[n]], "score": float(s[n])})
    out.sort(key=lambda d: -d["score"])
    return out[:max_det]


# ---------------------------------------------------------------- training targets and loss
def encode_targets(labels: list[dict], classes: list[str], grid_hw: tuple[int, int], stride: int,
                   flip_width: int | None = None) -> dict[str, np.ndarray]:
    """CenterNet targets on the patch grid.

    heat [nc, gh, gw]: Gaussian per object (sigma = box size / 6 in patches, >= 0.5) with exactly 1 at the
    centre cell; neg_w [gh, gw]: 0 for cells inside ignore boxes (no negative loss there); box [4, gh, gw]
    and box_w [gh, gw]: the target box for cells with Gaussian >= 0.3 (the smaller object wins overlaps).
    ``flip_width``: mirror the boxes for a horizontally flipped image of that width.
    """
    gh, gw = grid_hw
    nc = len(classes)
    heat = np.zeros((nc, gh, gw), np.float32)
    neg_w = np.ones((gh, gw), np.float32)
    box_t = np.zeros((4, gh, gw), np.float32)
    box_w = np.zeros((gh, gw), np.float32)
    owner = np.full((gh, gw), np.inf)
    cy = (np.arange(gh) + 0.5)[:, None] * stride
    cx = (np.arange(gw) + 0.5)[None, :] * stride
    I, J = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")

    def fl(b):
        b = [float(v) for v in b]
        return [flip_width - b[2], b[1], flip_width - b[0], b[3]] if flip_width else b

    for lb in labels:
        if lb.get("ignore"):
            x1, y1, x2, y2 = fl(lb["box"])
            neg_w[(cx > x1) & (cx < x2) & (cy > y1) & (cy < y2)] = 0.0
    objs = [(fl(lb["box"]), classes.index(lb["cls"])) for lb in labels
            if not lb.get("ignore") and lb["cls"] in classes]
    objs.sort(key=lambda o: -(o[0][2] - o[0][0]) * (o[0][3] - o[0][1]))
    for (x1, y1, x2, y2), k in objs:
        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        j0 = int(np.clip((x1 + x2) / 2 // stride, 0, gw - 1))
        i0 = int(np.clip((y1 + y2) / 2 // stride, 0, gh - 1))
        sx, sy = max(bw / stride / 6, 0.5), max(bh / stride / 6, 0.5)
        g = np.exp(-((J - j0) ** 2 / (2 * sx**2) + (I - i0) ** 2 / (2 * sy**2))).astype(np.float32)
        heat[k] = np.maximum(heat[k], g)
        heat[k, i0, j0] = 1.0
        neg_w[i0, j0] = 1.0
        area = bw * bh
        cells = (g >= 0.3) & (area <= owner)
        owner[cells] = area
        box_w[cells] = g[cells]
        box_t[:, cells] = np.array([x1, y1, x2, y2], np.float32)[:, None]
    return {"heat": heat, "neg_w": neg_w, "box": box_t, "box_w": box_w}


def det_loss(logits: torch.Tensor, reg: torch.Tensor, t: dict[str, torch.Tensor], stride: int,
             box_weight: float = 2.0) -> tuple[torch.Tensor, dict]:
    from torchvision.ops import generalized_box_iou_loss

    logits, reg = logits.float(), reg.float()
    heat_t = t["heat"]
    pos = heat_t.eq(1.0).float()
    neg = (1 - pos) * t["neg_w"][:, None]
    p = logits.sigmoid()
    pos_loss = -(F.logsigmoid(logits) * (1 - p) ** 2 * pos).sum()
    neg_loss = -(F.logsigmoid(-logits) * p**2 * (1 - heat_t) ** 4 * neg).sum()
    npos = pos.sum().clamp(min=1.0)
    cls = (pos_loss + neg_loss) / npos
    _, pb = decode_outputs(logits, reg, stride)
    m = t["box_w"] > 0
    if m.any():
        w = t["box_w"][m]
        pbm = pb.permute(0, 2, 3, 1)[m]
        tbm = t["box"].permute(0, 2, 3, 1)[m]
        giou = generalized_box_iou_loss(pbm, tbm, reduction="none")
        l1 = (pbm - tbm).abs().mean(dim=1) / stride
        box = (w * (giou + 0.05 * l1)).sum() / w.sum().clamp(min=1.0)
    else:
        box = logits.sum() * 0.0
    loss = cls + box_weight * box
    return loss, {"cls": float(cls.detach()), "box": float(box.detach())}
