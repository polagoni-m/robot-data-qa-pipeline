import numpy as np

from rdqa.drift import apply_shift, ks_pvalue, psi, window_alert


def test_psi_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    assert psi(a, b) < 0.02


def test_psi_grows_with_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=4000)
    values = [psi(ref, rng.normal(loc=m, size=4000)) for m in (0.0, 0.5, 1.0, 2.0)]
    assert values == sorted(values)
    assert values[-1] > 0.25


def test_psi_handles_constant_reference():
    assert np.isfinite(psi(np.ones(100), np.ones(50) * 2))


def test_ks_pvalue():
    rng = np.random.default_rng(2)
    assert ks_pvalue(rng.normal(size=500), rng.normal(size=500)) > 0.01
    assert ks_pvalue(rng.normal(size=500), rng.normal(loc=1, size=500)) < 1e-6


def test_window_alert_rules():
    rng = np.random.default_rng(3)
    ref = {"a": rng.normal(size=1000), "b": rng.normal(size=1000)}
    same = window_alert(ref, {"a": rng.normal(size=200), "b": rng.normal(size=200)}, 0.25, 0.01, 10)
    moved = window_alert(ref, {"a": rng.normal(loc=3, size=200), "b": rng.normal(size=200)}, 0.25, 0.01, 10)
    assert not same["psi_alert"] and not same["ks_alert"]
    assert moved["psi_alert"] and moved["ks_alert"]


def test_shifts_change_the_image_in_the_expected_direction():
    rng = np.random.default_rng(4)
    img = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    assert apply_shift(img, "darken", 3).mean() < img.mean()
    assert apply_shift(img, "fog", 3).std() < img.std()
    assert np.abs(np.diff(apply_shift(img, "blur", 3).astype(float), axis=1)).mean() < \
        np.abs(np.diff(img.astype(float), axis=1)).mean()
    assert np.array_equal(apply_shift(img, "none", 0), img)
