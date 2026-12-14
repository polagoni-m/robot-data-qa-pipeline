import numpy as np
import pytest

from rdqa.autolabel import nms, phrase_to_class
from rdqa.dataset import yolo_line
from rdqa.detector import coco_to_project
from rdqa.kitti import Calib, Tracklet, box_corners, project_box, reference_boxes
from rdqa.labelquality import audit_subset
from rdqa.mining import frame_signals
from rdqa.review.oracle import oracle_actions

PROMPTS = {"car": "car", "pedestrian": "pedestrian", "cyclist": "cyclist"}


def simple_calib():
    # velodyne x forward, y left, z up -> camera x right, y down, z forward
    Tr = np.eye(4)
    Tr[:3, :3] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    P2 = np.array([[700.0, 0, 621, 0], [0, 700.0, 187, 0], [0, 0, 1, 0]])
    return Calib(P2=P2, R0=np.eye(4), Tr=Tr)


def test_box_straight_ahead_projects_to_image_centre():
    c = simple_calib()
    b = project_box(c, box_corners(20.0, 0.0, -1.0, 0.0, 4.0, 1.8, 1.5))
    assert b is not None
    cx = (b[0] + b[2]) / 2
    assert abs(cx - 621) < 1.0 and b[3] > 187 > b[1] - 50


def test_box_behind_camera_is_dropped():
    assert project_box(simple_calib(), box_corners(-10.0, 0.0, -1.0, 0.0, 4.0, 1.8, 1.5)) is None


def test_reference_boxes_flags_far_and_lookalike_objects_as_ignore():
    c = simple_calib()
    pose_near = np.array([[15.0, 0, -1.0, 0, 0, 0]])
    pose_far = np.array([[120.0, 0, -1.0, 0, 0, 0]])
    ts = [Tracklet("Car", 1.5, 1.8, 4.0, 0, pose_near, np.array([0]), np.array([0])),
          Tracklet("Car", 1.5, 1.8, 4.0, 0, pose_far, np.array([0]), np.array([0])),
          Tracklet("Van", 2.0, 1.9, 5.0, 0, pose_near, np.array([0]), np.array([0]))]
    rb = reference_boxes(ts, c, 0)
    assert [(b.cls, b.ignore) for b in rb] == [("car", False), ("car", True), ("car", True)]


def test_phrase_mapping_and_nms():
    assert phrase_to_class("a cyclist", PROMPTS) == "cyclist"
    assert phrase_to_class("pedestrian", PROMPTS) == "pedestrian"
    assert phrase_to_class("tree", PROMPTS) is None
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], dtype=float)
    assert sorted(nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)) == [0, 2]


def test_yolo_line_normalises_and_clips():
    assert yolo_line(1, [-10, 0, 50, 50], 100, 100) == "1 0.250000 0.250000 0.500000 0.500000"


def test_coco_mapping_rider_becomes_cyclist():
    boxes = np.array([[100, 50, 140, 150], [95, 100, 150, 160], [300, 80, 400, 140], [500, 50, 530, 150]], float)
    out = coco_to_project(boxes, np.array([0.8, 0.7, 0.9, 0.6]), np.array([0, 1, 2, 0]))
    cls = sorted(d["cls"] for d in out)
    assert cls == ["car", "cyclist", "pedestrian"]
    cyc = next(d for d in out if d["cls"] == "cyclist")
    assert cyc["box"] == [95, 50, 150, 160] and cyc["score"] == pytest.approx(0.7)


def test_frame_signals():
    cfg = {"uncertain_low": 0.25, "uncertain_high": 0.45, "min_mask_fill": 0.35}
    labels = [{"cls": "car", "box": [0, 0, 50, 40], "score": 0.9, "mask_fill": 0.8},
              {"cls": "car", "box": [100, 0, 150, 40], "score": 0.3, "mask_fill": 0.8},
              {"cls": "car", "box": [200, 0, 250, 40], "score": 0.6, "mask_fill": 0.1}]
    other = [{"cls": "car", "box": [0, 0, 50, 40], "score": 0.8},
             {"cls": "car", "box": [400, 0, 450, 40], "score": 0.8}]
    s = frame_signals(labels, other, cfg, keep_score=0.35)
    assert (s["uncertain"], s["loose"], s["disagree"]) == (1, 1, 2)


def test_audit_subset_deterministic():
    ids = [f"f{i}" for i in range(100)]
    assert audit_subset(ids, 0.3, 7) == audit_subset(ids, 0.3, 7)
    assert len(audit_subset(ids, 0.3, 7)) == 30


def test_oracle_actions():
    labels = [{"id": 1, "cls": "car", "box": [0, 0, 50, 50]}, {"id": 2, "cls": "car", "box": [300, 0, 350, 50]},
              {"id": 3, "cls": "car", "box": [100, 0, 160, 50]}]
    ref = [{"cls": "car", "box": [0, 0, 50, 50], "ignore": False},
           {"cls": "car", "box": [100, 0, 125, 50], "ignore": False},
           {"cls": "pedestrian", "box": [500, 0, 520, 60], "ignore": False}]
    acts = oracle_actions(labels, ref, ["car", "pedestrian", "cyclist"])
    kinds = [(a["action"], a.get("label_id")) for a in acts]
    assert ("accept", 1) in kinds and ("delete", 2) in kinds and ("fix", 3) in kinds
    assert any(a["action"] == "add" and a["cls"] == "pedestrian" for a in acts)
