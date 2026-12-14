import numpy as np
import pytest

from rdqa.metrics import accumulate, evaluate_detections, iou_matrix, map_summary, match_frame, prf_at, voc_ap


def test_iou_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 50 / 150, 0.0])
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 3)


def test_match_counts_tp_fp_and_misses():
    gt = [[0, 0, 50, 50], [100, 0, 150, 50]]
    pred = [[0, 0, 50, 48], [300, 0, 350, 50], [1, 1, 50, 50]]
    m = match_frame(pred, [0.9, 0.8, 0.7], gt, [False, False])
    assert m.tp.tolist() == [True, False, False]  # duplicate of a matched box is a false positive
    assert m.fp.tolist() == [False, True, True]
    assert m.n_gt == 2 and m.missed == 1


def test_ignore_regions_neither_count_nor_penalise():
    gt = [[0, 0, 50, 50]]
    m = match_frame([[0, 0, 50, 50]], [0.9], gt, [True])
    assert m.n_gt == 0 and len(m.tp) == 0 and m.missed == 0


def test_small_predictions_dropped():
    m = match_frame([[0, 0, 50, 10]], [0.9], [], [], min_height=25)
    assert len(m.fp) == 0


def test_voc_ap_perfect_and_half():
    assert voc_ap(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == pytest.approx(1.0)
    assert voc_ap(np.array([0.5]), np.array([1.0])) == pytest.approx(0.5)


def test_map_and_prf_end_to_end():
    refs = {"f1": [{"cls": "car", "box": [0, 0, 50, 50], "ignore": False}],
            "f2": [{"cls": "car", "box": [0, 0, 50, 50], "ignore": False},
                   {"cls": "pedestrian", "box": [100, 0, 120, 60], "ignore": False}]}
    preds = {"f1": [{"cls": "car", "box": [0, 0, 50, 50], "score": 0.9}],
             "f2": [{"cls": "car", "box": [200, 0, 250, 50], "score": 0.95},
                    {"cls": "pedestrian", "box": [100, 0, 120, 60], "score": 0.6}]}
    per = evaluate_detections(preds, refs, ["car", "pedestrian", "cyclist"])
    s = map_summary(per)
    assert s["per_class"]["pedestrian"]["ap50"] == pytest.approx(1.0)
    assert s["per_class"]["cyclist"]["ap50"] is None  # no reference boxes -> excluded from the mean
    # car: ranks FP(0.95) then TP(0.9) -> precision 0.5 at recall 0.5, AP = 0.25
    assert s["per_class"]["car"]["ap50"] == pytest.approx(0.25)
    assert s["map50"] == pytest.approx((0.25 + 1.0) / 2)
    r = prf_at(per["car"], 0.92)
    assert (r["tp"], r["fp"], r["fn"]) == (0, 1, 2)
    assert accumulate(per["car"])["n_gt"] == 2
