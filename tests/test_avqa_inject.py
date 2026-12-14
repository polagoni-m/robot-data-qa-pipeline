import numpy as np
import pytest

from avqa_synth import synthetic_labels
from rdqa.avqa.inject import ERROR_TYPES, inject_errors


@pytest.fixture(scope="module")
def clean():
    return synthetic_labels(n_tracks=80, n_frames=25)


def test_counts_per_type_and_one_error_per_track(clean):
    cor, gt = inject_errors(clean, n_per_type=5, seed=3)
    for et in ERROR_TYPES:
        g = gt[gt["error_type"] == et]
        if et in ("size_jump", "duplicate"):  # several rows per error
            assert g.groupby(["drive", "track_id"]).ngroups == 5
        else:
            assert len(g) == 5
    # rows deleted by track_gap / added by duplicate
    deleted = sum(int(d.split()[1]) for d in gt[gt["error_type"] == "track_gap"]["detail"])
    added = (gt["error_type"] == "duplicate").sum()
    assert len(cor) == len(clean) - deleted + added


def test_deterministic_for_a_seed_and_different_across_seeds(clean):
    _, a = inject_errors(clean, 4, seed=1)
    _, b = inject_errors(clean, 4, seed=1)
    _, c = inject_errors(clean, 4, seed=2)
    assert a.equals(b)
    assert not a.equals(c)


def test_clean_input_is_not_modified(clean):
    before = clean.copy()
    inject_errors(clean, 4, seed=0)
    assert clean.equals(before)


def test_injected_rows_really_differ(clean):
    cor, gt = inject_errors(clean, 4, seed=5)
    key = ["drive", "track_id", "frame"]
    c = clean.set_index(key)
    k = cor.set_index(key)
    for r in gt[gt["error_type"] == "class_flip"].itertuples():
        assert k.at[(r.drive, r.track_id, r.frame), "cls"] != c.at[(r.drive, r.track_id, r.frame), "cls"]
    for r in gt[gt["error_type"] == "teleport"].itertuples():
        o, n = c.loc[(r.drive, r.track_id, r.frame)], k.loc[(r.drive, r.track_id, r.frame)]
        assert np.hypot(n.xw - o.xw, n.yw - o.yw) == pytest.approx(r.magnitude)
        assert np.hypot(n.x - o.x, n.y - o.y) == pytest.approx(r.magnitude)  # ego and world frame agree
    for r in gt[gt["error_type"] == "track_gap"].itertuples():
        frames = cor[(cor.drive == r.drive) & (cor.track_id == r.track_id)]["frame"].to_numpy()
        i = list(frames).index(r.frame)
        assert frames[i] - frames[i - 1] == int(r.detail.split()[1]) + 1
    for r in gt[gt["error_type"] == "id_switch"].itertuples():
        new = cor[(cor.drive == r.drive) & (cor.track_id == r.track_id)]
        assert new["frame"].min() == r.frame and r.track_id not in set(clean[clean.drive == r.drive]["track_id"])


def test_too_few_tracks_raises(clean):
    with pytest.raises(ValueError):
        inject_errors(clean.head(100), 10, seed=0)
