"""Synthetic tracked 3D labels for the AV label-QA tests (no KITTI data needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rdqa.avqa.labels3d import LABEL_COLUMNS


def track_rows(drive, tid, cls, x0, y0, vx, vy, n, first=0, dims=(1.5, 1.8, 4.2), dt=0.1):
    h, w, l = dims
    yaw = float(np.arctan2(vy, vx)) if (vx or vy) else 0.0
    rows = []
    for k in range(n):
        f = first + k
        x, y = x0 + vx * k * dt, y0 + vy * k * dt
        # ego parked at the world origin facing +x: ego frame == world frame
        rows.append((drive, tid, f, f * dt, cls, h, w, l, x, y, -1.0, yaw, x, y, -1.0, yaw, 0.0, 0, 0))
    return rows


def synthetic_labels(n_tracks: int = 60, n_frames: int = 30, seed: int = 0) -> pd.DataFrame:
    """Smooth, error-free tracks on a grid of lanes (at least 6 m apart, so nothing overlaps)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_tracks):
        drive = f"synth_{i % 2}"
        cls = ["Car", "Car", "Van", "Pedestrian", "Cyclist"][i % 5]
        dims = {"Pedestrian": (1.7, 0.6, 0.8), "Cyclist": (1.7, 0.6, 1.7)}.get(cls, (1.5, 1.8, 4.2))
        speed = {"Pedestrian": 1.4, "Cyclist": 5.0}.get(cls, 10.0)
        lane = i // 2
        rows += track_rows(drive, lane, cls, 5.0 + rng.uniform(0, 3), 6.0 * lane - 100, speed, 0.0, n_frames,
                           first=int(rng.integers(0, 5)), dims=dims)
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)


def ego_static(drives, n_frames=60, dt=0.1) -> pd.DataFrame:
    out = []
    for d in drives:
        f = np.arange(n_frames)
        out.append(pd.DataFrame({"drive": d, "frame": f, "t": f * dt, "xw": 0.0, "yw": 0.0, "yaww": 0.0,
                                 "vxw": 0.0, "vyw": 0.0, "speed": 0.0, "yaw_rate": 0.0, "acc_fwd": 0.0}))
    return pd.concat(out, ignore_index=True)
