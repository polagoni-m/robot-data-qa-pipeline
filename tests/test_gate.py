import numpy as np

from rdqa.gate import decide, letterbox


def test_promote_when_margin_met_and_parity_ok():
    d = decide(0.40, 0.45, 0.02, parity_ok=True)
    assert d["promote"] and d["metric_ok"] and d["delta"] == 0.05


def test_reject_when_improvement_below_margin():
    d = decide(0.40, 0.41, 0.02)
    assert not d["promote"] and not d["metric_ok"]


def test_reject_when_candidate_worse():
    assert not decide(0.40, 0.30, 0.0)["promote"]


def test_margin_is_inclusive():
    assert decide(0.40, 0.42, 0.02)["promote"]


def test_parity_failure_blocks_promotion():
    d = decide(0.40, 0.60, 0.02, parity_ok=False)
    assert d["metric_ok"] and not d["promote"]


def test_letterbox_shape_and_padding():
    img = np.full((375, 1242, 3), 255, dtype=np.uint8)
    out = letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    assert out[0, 0, 0] == 114 and out[320, 320, 0] == 255
