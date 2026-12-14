"""Stage 2a: open-vocabulary auto-labelling (Grounding DINO tiny) with SAM box-to-mask refinement."""

from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image
from sqlalchemy import delete

from .catalog import Label, assets_by_split, session_factory
from .config import Settings
from .storage import get_store
from .utils import log, write_json


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    from .metrics import iou_matrix

    order = list(np.argsort(-scores))
    keep = []
    ious = iou_matrix(boxes, boxes)
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if ious[i, j] < iou_thr]
    return keep


def phrase_to_class(phrase: str, prompts: dict[str, str]) -> str | None:
    phrase = phrase.lower().strip()
    # longest prompt first so "cyclist" is not shadowed by a shorter overlapping prompt
    for cls, p in sorted(prompts.items(), key=lambda kv: -len(kv[1])):
        if p.lower() in phrase:
            return cls
    return None


class AutoLabeler:
    def __init__(self, cfg: dict, device: str = "cuda"):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.cfg = cfg
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.proc = AutoProcessor.from_pretrained(cfg["detector"])
        self.det = AutoModelForZeroShotObjectDetection.from_pretrained(cfg["detector"]).to(self.device).eval()
        self.text = " . ".join(cfg["prompts"].values()) + " ."
        self.sam = None
        if cfg.get("use_sam", True):
            from transformers import SamModel, SamProcessor

            self.sam_proc = SamProcessor.from_pretrained(cfg["segmenter"])
            self.sam = SamModel.from_pretrained(cfg["segmenter"]).to(self.device).eval()

    def detect(self, img: Image.Image) -> list[dict]:
        import torch

        inputs = self.proc(images=img, text=self.text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.det(**inputs)
        res = self.proc.post_process_grounded_object_detection(
            out, inputs["input_ids"], threshold=self.cfg["box_threshold"], text_threshold=self.cfg["text_threshold"],
            target_sizes=[(img.height, img.width)],
        )[0]
        phrases = res.get("text_labels", res.get("labels"))
        dets = []
        for box, score, ph in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), phrases):
            cls = phrase_to_class(str(ph), self.cfg["prompts"])
            if cls is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            if y2 - y1 < self.cfg["min_height_px"] or (x2 - x1) > 0.9 * img.width:
                continue
            dets.append({"cls": cls, "box": [x1, y1, x2, y2], "score": float(score)})
        if dets:
            keep = nms(np.array([d["box"] for d in dets]), np.array([d["score"] for d in dets]), self.cfg["nms_iou"])
            dets = [dets[i] for i in keep]
        return dets

    def refine(self, img: Image.Image, dets: list[dict]) -> list[dict]:
        """SAM mask per box; mask_fill = mask pixels inside the box / box area (low = loose or wrong box)."""
        import torch

        if self.sam is None or not dets:
            return dets
        boxes = [[d["box"] for d in dets]]
        inputs = self.sam_proc(img, input_boxes=boxes, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.sam(**inputs, multimask_output=False)
        masks = self.sam_proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
        )[0]  # [N, 1, H, W]
        iou_pred = out.iou_scores.cpu().numpy().reshape(len(dets), -1)[:, 0]
        for d, m, q in zip(dets, masks, iou_pred):
            m = m[0].numpy().astype(bool)
            x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
            area = max((x2 - x1) * (y2 - y1), 1)
            d["mask_fill"] = round(float(m[y1:y2, x1:x2].sum()) / area, 4)
            d["sam_iou_pred"] = round(float(q), 4)
            ys, xs = np.nonzero(m)
            if len(xs):
                d["mask_box"] = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        return dets


def run(settings: Settings, params: dict, splits=("train_pool",), device: str | None = None) -> dict:
    cfg = params["autolabel"]
    store = get_store(settings)
    Session = session_factory(settings.db_url)
    t0 = time.perf_counter()
    labeler = AutoLabeler(cfg, device or settings.device)
    t_load = time.perf_counter() - t0
    out: dict[str, list[dict]] = {}
    n = 0
    t1 = time.perf_counter()
    with Session() as s:
        for split in splits:
            for a in assets_by_split(s, split):
                if a.qc_passed is False:
                    continue
                img = Image.open(io.BytesIO(store.get(a.meta["key"]))).convert("RGB")
                dets = labeler.refine(img, labeler.detect(img))
                out[a.uid] = dets
                s.execute(delete(Label).where(Label.asset_id == a.id))
                for d in dets:
                    s.add(Label(asset_id=a.id, cls=d["cls"], x1=d["box"][0], y1=d["box"][1], x2=d["box"][2],
                                y2=d["box"][3], score=d["score"], mask_fill=d.get("mask_fill"), source="gdino",
                                status="auto"))
                n += 1
                if n % 50 == 0:
                    log.info("auto-labelled %d frames", n)
                    s.commit()
        s.commit()
    dt = time.perf_counter() - t1
    path = settings.data_dir / "autolabels" / "autolabels.json"
    write_json(path, out)
    store.put("autolabels/autolabels.json", path.read_bytes(), "application/json")
    summary = {"frames": n, "labels": sum(len(v) for v in out.values()), "device": labeler.device,
               "model_load_s": round(t_load, 2), "label_time_s": round(dt, 2),
               "s_per_frame": round(dt / max(n, 1), 3), "detector": cfg["detector"], "segmenter": cfg["segmenter"]}
    log.info("autolabel: %s", summary)
    return summary
