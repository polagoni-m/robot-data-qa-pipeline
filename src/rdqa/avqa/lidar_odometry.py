"""Ego velocity from LiDAR scan matching, used where the OXTS velocity of a drive cannot be trusted.

Why: the world frame of the label checks is built by integrating the OXTS velocities (see
``labels3d``). In KITTI drive 0093 the OXTS velocity itself is wrong for long stretches: around frame
153 it reports a sideways velocity ``vl`` of 7.3 m/s, and around frame 271 a forward velocity of
-4.7 m/s while the car drives forward. Integrated, that error moves every object in the world frame.

How: consecutive Velodyne scans are aligned with point-to-point ICP (ground and the points within 3 m
of the sensor removed; moving objects are down-weighted by a trimmed residual threshold). The
translation between scans ``a`` and ``b`` divided by ``t_b - t_a`` is the Velodyne velocity at the
midpoint time; it is moved to the IMU origin with the lever arm (``v + w x r``), rotated into the IMU
axes and interpolated to every frame. Only the scans that exist on disk are used (the local KITTI copy
keeps every second scan, so the velocity is measured at 5 Hz).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

VELO_HEIGHT_M = 1.73  # Velodyne height above the road on the KITTI car
FIT_M = 0.3  # a point of scan b is an inlier when it lies within this distance of scan a after alignment


def load_scan(path: Path, min_range: float = 3.0, max_range: float = 40.0, step: int = 3) -> np.ndarray:
    """[M, 3] points of one KITTI ``.bin`` scan without the ground, near points and far points."""
    p = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    r = np.hypot(p[:, 0], p[:, 1])
    keep = (r > min_range) & (r < max_range) & (p[:, 2] > -VELO_HEIGHT_M + 0.43)
    return p[keep][::step]


def _rigid_fit(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimising |a - (R b + t)| (Kabsch)."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((b - cb).T @ (a - ca))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, ca - r @ cb


def icp(a: np.ndarray, b: np.ndarray, r0: np.ndarray | None = None, t0: np.ndarray | None = None,
        iters: int = 30) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Aligns scan ``b`` to scan ``a``: returns (R, t, inlier RMSE m, inlier fraction), with a ~ R b + t."""
    r = np.eye(3) if r0 is None else r0.copy()
    t = np.zeros(3) if t0 is None else t0.copy()
    tree = cKDTree(a)
    rmse, frac = np.inf, 0.0
    for k in range(iters):
        bt = b @ r.T + t
        d, i = tree.query(bt)
        thr = 2.0 if k < 5 else max(3.0 * float(np.median(d)), 0.2)
        m = d < thr
        if m.sum() < 50:
            break
        dr, dt = _rigid_fit(a[i[m]], bt[m])
        r, t = dr @ r, dr @ t + dt
        rmse = float(np.sqrt(np.mean(d[m] ** 2)))
    d, _ = tree.query(b @ r.T + t)
    frac = float(np.mean(d < FIT_M))  # fixed-threshold fitness, comparable between starting guesses
    return r, t, rmse, frac


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def scan_velocities(velo_dir: Path, ts: np.ndarray, yaw: np.ndarray, every: int = 1,
                    v_guess: np.ndarray | None = None) -> pd.DataFrame:
    """Velodyne velocity between consecutive available scans (every ``every``-th pair).

    Columns: frame_a, frame_b, t_mid, vx, vy (Velodyne axes of scan a, m/s), wz (rad/s), rmse, inlier_frac
    (share of scan-b points within ``FIT_M`` of scan a after alignment). ``yaw`` (OXTS heading per frame)
    initialises the rotation. ICP is started from zero motion, from the previous pair's velocity and from
    ``v_guess`` ([N, 2] forward / left, e.g. the OXTS velocity, even if it is unreliable); the start with
    the best fitness is kept, because point-to-point ICP can lock onto the wrong match at speed.
    """
    frames = sorted(int(p.stem) for p in Path(velo_dir).glob("*.bin") if int(p.stem) < len(ts))
    pairs = list(zip(frames[:-1], frames[1:]))[::every]
    rows, v_prev, b_prev = [], None, None
    for fa, fb in pairs:
        dt = ts[fb] - ts[fa]
        a = load_scan(Path(velo_dir) / f"{fa:010d}.bin")
        b = load_scan(Path(velo_dir) / f"{fb:010d}.bin")
        starts = [np.zeros(3)]
        if v_prev is not None and b_prev == fa:
            starts.append(v_prev * dt)  # constant velocity
        if v_guess is not None:
            starts.append(np.r_[v_guess[fa:fb + 1].mean(axis=0) * dt, 0.0])
        r0 = _rot_z(yaw[fb] - yaw[fa])
        r, t, rmse, frac = max((icp(a, b, r0=r0, t0=t0) for t0 in starts), key=lambda x: x[3])
        v = t / dt
        rows.append((fa, fb, 0.5 * (ts[fa] + ts[fb]), v[0], v[1], np.arctan2(r[1, 0], r[0, 0]) / dt, rmse, frac))
        v_prev, b_prev = v, fb
    return pd.DataFrame(rows, columns=["frame_a", "frame_b", "t_mid", "vx", "vy", "wz", "rmse", "inlier_frac"])


def pair_imu_velocity(sv: pd.DataFrame, T_velo_imu: np.ndarray) -> np.ndarray:
    """[P, 2] forward / left IMU velocity per scan pair. ``T_velo_imu``: IMU -> Velodyne coordinates."""
    r = T_velo_imu[:3, 3]  # IMU origin in Velodyne coordinates; v_imu = v_velo + w x r
    v = np.stack([sv["vx"] - sv["wz"] * r[1], sv["vy"] + sv["wz"] * r[0], np.zeros(len(sv))], axis=1)
    return (v @ T_velo_imu[:3, :3])[:, :2]  # rows of R^T v: Velodyne axes -> IMU axes


def imu_velocity_from_scans(sv: pd.DataFrame, ts: np.ndarray, T_velo_imu: np.ndarray,
                            min_inlier_frac: float = 0.5) -> np.ndarray:
    """[N, 2] forward / left IMU velocity at every frame time, interpolated between scan-pair midpoints."""
    ok = sv[sv["inlier_frac"] >= min_inlier_frac]
    if len(ok) < 2:
        raise ValueError("too few aligned scan pairs for a LiDAR velocity")
    v = pair_imu_velocity(ok, T_velo_imu)
    t = ok["t_mid"].to_numpy()
    return np.stack([np.interp(ts, t, v[:, 0]), np.interp(ts, t, v[:, 1])], axis=1)


def oxts_vs_lidar(sv: pd.DataFrame, oxts_vf_vl: np.ndarray, T_velo_imu: np.ndarray,
                  min_inlier_frac: float = 0.5) -> dict:
    """Agreement of the OXTS horizontal velocity (vf, vl) with the scan-matching velocity, per checked pair."""
    ok = sv[sv["inlier_frac"] >= min_inlier_frac]
    out = {"pairs_checked": int(len(ok)), "pairs_rejected": int(len(sv) - len(ok))}
    if not len(ok):
        return out
    vo = np.array([oxts_vf_vl[a:b + 1].mean(axis=0) for a, b in zip(ok["frame_a"], ok["frame_b"])])
    vl = pair_imu_velocity(ok, T_velo_imu)
    diff = np.linalg.norm(vo - vl, axis=1)
    out.update({"median_abs_diff_mps": round(float(np.median(diff)), 3),
                "p95_abs_diff_mps": round(float(np.quantile(diff, 0.95)), 3),
                "max_abs_diff_mps": round(float(diff.max()), 3),
                "median_lidar_speed_mps": round(float(np.median(np.hypot(vl[:, 0], vl[:, 1]))), 3),
                "median_oxts_speed_mps": round(float(np.median(np.hypot(vo[:, 0], vo[:, 1]))), 3)})
    return out
