import math

import numpy as np
import pandas as pd
import pytest

from rdqa.avqa import lidar_odometry as lo
from rdqa.avqa.labels3d import oxts_poses


def scene(seed=0, n=40000):
    """Walls, a corner and poles around the sensor (no ground), all above the ground cut."""
    rng = np.random.default_rng(seed)
    pts = []
    for x0, y0, x1, y1 in [(-30, 12, 30, 12), (-30, -10, 30, -10), (25, -10, 25, 12), (8, 4, 14, 9)]:
        s = rng.uniform(0, 1, n // 5)
        pts.append(np.c_[x0 + s * (x1 - x0), y0 + s * (y1 - y0), rng.uniform(-1.0, 2.0, len(s))])
    for px, py in [(6, -5), (-7, 6), (15, -3), (-12, -6)]:
        a = rng.uniform(0, 2 * np.pi, n // 20)
        pts.append(np.c_[px + 0.3 * np.cos(a), py + 0.3 * np.sin(a), rng.uniform(-1.0, 2.0, len(a))])
    return np.concatenate(pts)


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def test_icp_recovers_a_known_motion():
    a = scene()
    R, t = rz(0.05), np.array([1.2, 0.3, 0.0])
    b = (a - t) @ R  # b = R^T (a - t), so a = R b + t
    r_est, t_est, rmse, frac = lo.icp(a, b)
    assert t_est[:2] == pytest.approx(t[:2], abs=0.02)
    assert math.atan2(r_est[1, 0], r_est[0, 0]) == pytest.approx(0.05, abs=2e-3)
    assert frac > 0.9 and rmse < 0.05


def test_scan_velocities_reads_bins_and_divides_by_time(tmp_path):
    a = scene(1)
    t = np.array([1.0, 0.1, 0.0])  # 1 m forward between frame 0 and frame 2 (0.2 s): 5 m/s
    for f, pts in [(0, a), (2, a - t)]:
        np.c_[pts, np.zeros(len(pts))].astype(np.float32).tofile(tmp_path / f"{f:010d}.bin")
    ts = np.array([0.0, 0.1, 0.2])
    sv = lo.scan_velocities(tmp_path, ts, yaw=np.zeros(3))
    assert list(sv[["frame_a", "frame_b"]].iloc[0]) == [0, 2]
    assert sv["t_mid"].iloc[0] == pytest.approx(0.1)
    assert (sv["vx"].iloc[0], sv["vy"].iloc[0]) == pytest.approx((5.0, 0.5), abs=0.1)


def test_imu_velocity_adds_the_lever_arm_and_interpolates():
    # Velodyne turning on the spot at 0.5 rad/s; the IMU sits 0.8 m behind it: it moves sideways at -0.4 m/s
    T = np.eye(4)
    T[:3, 3] = [-0.8, 0.0, 0.0]  # IMU origin in Velodyne coordinates
    sv = pd.DataFrame({"frame_a": [0, 2], "frame_b": [2, 4], "t_mid": [0.1, 0.3], "vx": [0.0, 2.0], "vy": 0.0,
                       "wz": 0.5, "rmse": 0.01, "inlier_frac": 1.0})
    v = lo.imu_velocity_from_scans(sv, np.array([0.0, 0.1, 0.2, 0.3, 0.4]), T)
    assert v[1] == pytest.approx([0.0, -0.4])
    assert v[2] == pytest.approx([1.0, -0.4])  # halfway between the two pair midpoints
    assert v[0] == pytest.approx([0.0, -0.4]) and v[4] == pytest.approx([2.0, -0.4])  # held at the ends


def test_rejected_pairs_are_not_used_and_oxts_disagreement_is_reported():
    T = np.eye(4)
    sv = pd.DataFrame({"frame_a": [0, 2, 4], "frame_b": [2, 4, 6], "t_mid": [0.1, 0.3, 0.5], "vx": [5.0, 99.0, 5.0],
                       "vy": 0.0, "wz": 0.0, "rmse": 0.01, "inlier_frac": [1.0, 0.1, 1.0]})
    v = lo.imu_velocity_from_scans(sv, np.arange(7) * 0.1, T)
    assert np.allclose(v[:, 0], 5.0)
    oxts = np.c_[np.r_[[5.0] * 4, [-3.0] * 3], np.zeros(7)]  # OXTS forward velocity flips sign at frame 4
    r = lo.oxts_vs_lidar(sv, oxts, T)
    assert r["pairs_checked"] == 2 and r["pairs_rejected"] == 1
    assert r["max_abs_diff_mps"] == pytest.approx(8.0) and r["median_abs_diff_mps"] == pytest.approx(4.0)


def test_velocity_override_replaces_oxts_velocity_in_dead_reckoning():
    n = 11
    ox = np.zeros((n, 30))
    ox[:, 8] = 10.0  # OXTS vf says 10 m/s
    vel = np.c_[np.full(n, 4.0), np.full(n, 1.0)]  # measured: 4 m/s forward, 1 m/s left
    T = oxts_poses(ox, np.arange(n) * 0.1, vel)
    assert T[-1, :3, 3] == pytest.approx([4.0, 1.0, 0.0], abs=1e-9)
    assert oxts_poses(ox, np.arange(n) * 0.1)[-1, :3, 3] == pytest.approx([10.0, 0.0, 0.0], abs=1e-9)
