"""YOLO detector wrapper returning {cls, box, score} dicts in the project's class names.

A COCO-pretrained model is mapped zero-shot: car -> car, person -> pedestrian, and a person whose box
overlaps a bicycle/motorcycle box becomes a cyclist (box = union of both), since COCO has no rider class.
"""

from __future__ import annotations

import numpy as np

from .metrics import iou_matrix

COCO_PERSON, COCO_BICYCLE, COCO_CAR, COCO_MOTORCYCLE = 0, 1, 2, 3


def coco_to_project(boxes: np.ndarray, scores: np.ndarray, cls_ids: np.ndarray) -> list[dict]:
    out = []
    persons = [i for i, c in enumerate(cls_ids) if c == COCO_PERSON]
    bikes = [i for i, c in enumerate(cls_ids) if c in (COCO_BICYCLE, COCO_MOTORCYCLE)]
    used_bikes = set()
    for i in persons:
        pb = boxes[i]
        best, best_j = 0.0, -1
        for j in bikes:
            bb = boxes[j]
            # rider: horizontal overlap and bike lower half below the person's centre
            ov = min(pb[2], bb[2]) - max(pb[0], bb[0])
            if ov > 0.3 * (bb[2] - bb[0]) and bb[3] > (pb[1] + pb[3]) / 2:
                iou = iou_matrix(pb[None], bb[None])[0, 0]
                if iou >= best:
                    best, best_j = iou, j
        if best_j >= 0:
            bb = boxes[best_j]
            used_bikes.add(best_j)
            u = [min(pb[0], bb[0]), min(pb[1], bb[1]), max(pb[2], bb[2]), max(pb[3], bb[3])]
            out.append({"cls": "cyclist", "box": [float(v) for v in u], "score": float(min(scores[i], scores[best_j]))})
        else:
            out.append({"cls": "pedestrian", "box": [float(v) for v in pb], "score": float(scores[i])})
    for i, c in enumerate(cls_ids):
        if c == COCO_CAR:
            out.append({"cls": "car", "box": [float(v) for v in boxes[i]], "score": float(scores[i])})
    return out


class YoloDetector:
    def __init__(self, weights: str, device: str = "cuda", imgsz: int = 960, conf: float = 0.05):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.names = self.model.names
        self.coco = len(self.names) == 80
        self.device = device
        self.imgsz = imgsz
        self.conf = conf

    def __call__(self, images) -> list[list[dict]]:
        res = self.model.predict(images, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)
        out = []
        for r in res:
            b = r.boxes.xyxy.cpu().numpy()
            s = r.boxes.conf.cpu().numpy()
            c = r.boxes.cls.cpu().numpy().astype(int)
            if self.coco:
                out.append(coco_to_project(b, s, c))
            else:
                out.append([{"cls": self.names[int(k)], "box": [float(v) for v in bb], "score": float(ss)}
                            for bb, ss, k in zip(b, s, c)])
        return out
