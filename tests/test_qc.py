import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from rdqa.faults import EPISODE_FAULTS, IMAGE_FAULTS, inject_episode, inject_image
from rdqa.qc import EpisodeQCConfig, ImageQCConfig, check_episode, check_image
from rdqa.storage import sha256


def make_episode(n=60, fps=10.0):
    t = np.arange(n) / fps
    state = [np.r_[0.5, 0.0, 0.2 + 0.001 * i, 0.04, np.zeros(7)].astype(np.float32) for i in range(n)]
    action = [np.array([0.5, 0.0, 0.2 + 0.001 * i, float(i > n // 2)], dtype=np.float32) for i in range(n)]
    return pd.DataFrame({"observation.state": state, "action": action, "timestamp": t,
                         "frame_index": np.arange(n), "episode_index": 0})


def failed(checks):
    return {c.name for c in checks if not c.passed}


def test_clean_episode_passes():
    assert failed(check_episode(make_episode(), EpisodeQCConfig(), expected_length=60)) == set()


@pytest.mark.parametrize("fault", sorted(EPISODE_FAULTS))
def test_each_episode_fault_is_caught_by_its_check(fault):
    df = inject_episode(make_episode(), fault, np.random.default_rng(0))
    assert EPISODE_FAULTS[fault] in failed(check_episode(df, EpisodeQCConfig(), expected_length=60))


def test_missing_column_fails_schema():
    df = make_episode().drop(columns=["action"])
    assert failed(check_episode(df, EpisodeQCConfig())) == {"schema"}


def test_truncated_episode_detected_from_metadata_length():
    df = make_episode().iloc[:50]
    assert "dropped_frames" in failed(check_episode(df, EpisodeQCConfig(), expected_length=60))


def textured_png(w=1242, h=375, seed=0):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_clean_image_passes():
    checks, rgb = check_image(textured_png(), ImageQCConfig(), {}, "a", "x")
    assert failed(checks) == set() and rgb.shape == (375, 1242, 3)


@pytest.mark.parametrize("fault", sorted(IMAGE_FAULTS))
def test_each_image_fault_is_caught_by_its_check(fault):
    cfg = ImageQCConfig()
    src, other = textured_png(seed=1), textured_png(seed=2)
    seen = {}
    check_image(other, cfg, seen, "other", sha256(other))
    data = inject_image(src, fault, np.random.default_rng(0), other=other)
    checks, _ = check_image(data, cfg, seen, "x", sha256(data))
    assert IMAGE_FAULTS[fault] in failed(checks)
