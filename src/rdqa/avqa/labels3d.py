"""Tracked 3D labels from KITTI raw tracklets, placed in a world frame with the OXTS ego poses.

One row per (drive, track, frame). Positions are kept twice:

* ``x, y, z, yaw``: Velodyne (ego) frame as annotated (x forward, y left, z up; box bottom centre).
* ``xw, yw, zw, yaww``: a world frame fixed to the first OXTS pose of the drive. Static objects stay
  put in this frame, so per-object speed and heading changes can be computed without ego motion.

Ego poses: orientation from the OXTS roll/pitch/yaw; position by integrating the OXTS velocities
(``vf, vl`` rotated by the yaw, ``vu``) over the timestamps (dead reckoning). The KITTI devkit instead
projects latitude/longitude with a Mercator scale (``oxts_poses_mercator``); that position has GPS jumps
(drive 0093 moves 9.1 m in 0.1 s around frame 152 while ``vf`` stays below 9 m/s), which would make
every object in those frames look like it teleported. Dead reckoning drifts slowly but is locally
smooth, which is what the frame-to-frame label checks need. ``calib_imu_to_velo.txt`` links the IMU
and the Velodyne.

Dead reckoning is only as good as the OXTS velocity. In drive 0093 that velocity is wrong too (a 7.3 m/s
sideways ``vl`` around frame 153, a negative ``vf`` around frame 271 while the car drives forward), so
``load_drive`` accepts a replacement forward / left velocity per frame (``vel_fl``), measured by LiDAR
scan matching (``lidar_odometry``) for the drives where the OXTS velocity disagrees with the scans.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..kitti import parse_timestamps, parse_tracklets

EARTH_RADIUS = 6378137.0
OXTS_FIELDS = [
    "lat", "lon", "alt", "roll", "pitch", "yaw", "vn", "ve", "vf", "vl", "vu", "ax", "ay", "az", "af", "al",
    "au", "wx", "wy", "wz", "wf", "wl", "wu", "pos_accuracy", "vel_accuracy", "navstat", "numsats",
    "posmode", "velmode", "orimode",
]
LABEL_COLUMNS = [
    "drive", "track_id", "frame", "t", "cls", "h", "w", "l", "x", "y", "z", "yaw",
    "xw", "yw", "zw", "yaww", "ego_yaw", "occlusion", "truncation",
]


def rot_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def load_oxts(drive_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns ([N, 30] OXTS packets, [N] timestamps in seconds since the first packet)."""
    files = sorted((drive_dir / "oxts" / "data").glob("*.txt"))
    data = np.array([[float(v) for v in f.read_text().split()] for f in files], dtype=np.float64)
    ts = np.asarray(parse_timestamps(drive_dir / "oxts" / "timestamps.txt"), dtype=np.float64)[: len(data)]
    return data, ts - ts[0]


def oxts_poses(oxts: np.ndarray, ts: np.ndarray, vel_fl: np.ndarray | None = None) -> np.ndarray:
    """[N, 4, 4] IMU-to-world transforms, world = first IMU pose; position by dead reckoning.

    ``vel_fl``: optional [N, 2] forward / left velocity replacing the OXTS ``vf`` / ``vl``.
    """
    idx = {k: OXTS_FIELDS.index(k) for k in ("roll", "pitch", "yaw", "vf", "vl", "vu")}
    n = len(oxts)
    R = np.stack([rot_xyz(r, p, y) for r, p, y in oxts[:, [idx["roll"], idx["pitch"], idx["yaw"]]]])
    yaw = oxts[:, idx["yaw"]]
    vf, vl = (oxts[:, idx["vf"]], oxts[:, idx["vl"]]) if vel_fl is None else (vel_fl[:, 0], vel_fl[:, 1])
    v = np.stack([np.cos(yaw) * vf - np.sin(yaw) * vl,
                  np.sin(yaw) * vf + np.cos(yaw) * vl,
                  oxts[:, idx["vu"]]], axis=1)
    pos = np.zeros((n, 3))
    for k in range(1, n):  # trapezoidal integration
        pos[k] = pos[k - 1] + 0.5 * (v[k - 1] + v[k]) * (ts[k] - ts[k - 1])
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, :3, :3] = R
    poses[:, :3, 3] = pos
    T0inv = np.linalg.inv(poses[0])
    return np.einsum("ij,njk->nik", T0inv, poses)


def oxts_poses_mercator(oxts: np.ndarray) -> np.ndarray:
    """[N, 4, 4] IMU-to-world transforms from GPS lat/lon (KITTI devkit); kept for the GPS-jump report."""
    scale = np.cos(oxts[0, 0] * np.pi / 180.0)
    poses = []
    for lat, lon, alt, roll, pitch, yaw in oxts[:, :6]:
        tx = scale * lon * np.pi * EARTH_RADIUS / 180.0
        ty = scale * EARTH_RADIUS * np.log(np.tan((90.0 + lat) * np.pi / 360.0))
        T = np.eye(4)
        T[:3, :3] = rot_xyz(roll, pitch, yaw)
        T[:3, 3] = [tx, ty, alt]
        poses.append(T)
    poses = np.stack(poses)
    T0inv = np.linalg.inv(poses[0])
    return np.einsum("ij,njk->nik", T0inv, poses)


def read_imu_to_velo(path: Path) -> np.ndarray:
    vals = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            try:
                vals[k.strip()] = np.array([float(x) for x in v.split()])
            except ValueError:
                pass
    T = np.eye(4)
    T[:3, :3] = vals["R"].reshape(3, 3)
    T[:3, 3] = vals["T"]
    return T  # p_velo = T @ p_imu


@dataclass
class DriveData:
    drive: str
    labels: pd.DataFrame  # LABEL_COLUMNS
    ego: pd.DataFrame  # frame, t, xw, yw, yaww, speed, yaw_rate, acc_fwd


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def load_drive(kitti_root: Path, oxts_root: Path, drive: str, vel_fl: np.ndarray | None = None) -> DriveData:
    date = drive[:10]
    ddir = Path(kitti_root) / date / drive
    oxts, ts = load_oxts(Path(oxts_root) / date / drive)
    T_w_imu = oxts_poses(oxts, ts, vel_fl)
    T_imu_velo = np.linalg.inv(read_imu_to_velo(Path(kitti_root) / date / "calib_imu_to_velo.txt"))
    T_w_velo = np.einsum("nij,jk->nik", T_w_imu, T_imu_velo)
    ego_yaw = np.arctan2(T_w_velo[:, 1, 0], T_w_velo[:, 0, 0])
    n = len(T_w_velo)

    rows = []
    for tid, trk in enumerate(parse_tracklets(ddir / "tracklet_labels.xml")):
        for k, (tx, ty, tz, _rx, _ry, rz) in enumerate(trk.poses):
            f = trk.first_frame + k
            if f >= n:
                break
            pw = T_w_velo[f] @ np.array([tx, ty, tz, 1.0])
            dw = T_w_velo[f, :3, :3] @ np.array([np.cos(rz), np.sin(rz), 0.0])
            rows.append((drive, tid, f, ts[f], trk.object_type, trk.h, trk.w, trk.l, tx, ty, tz, rz,
                         pw[0], pw[1], pw[2], float(np.arctan2(dw[1], dw[0])), ego_yaw[f],
                         int(trk.occlusion[k]), int(trk.truncation[k])))
    labels = pd.DataFrame(rows, columns=LABEL_COLUMNS)

    pos = T_w_velo[:, :3, 3]
    vel = np.gradient(pos[:, :2], ts, axis=0)  # central differences, world frame
    ego = pd.DataFrame({
        "drive": drive, "frame": np.arange(n), "t": ts, "xw": pos[:, 0], "yw": pos[:, 1], "yaww": ego_yaw,
        "vxw": vel[:, 0], "vyw": vel[:, 1], "speed": np.hypot(vel[:, 0], vel[:, 1]),
        "yaw_rate": oxts[:, OXTS_FIELDS.index("wu")], "acc_fwd": oxts[:, OXTS_FIELDS.index("af")],
    })
    return DriveData(drive, labels, ego)


def load_drives(kitti_root: Path, oxts_root: Path, drives: list[str],
                vel_overrides: dict[str, np.ndarray] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    vel_overrides = vel_overrides or {}
    out = [load_drive(kitti_root, oxts_root, d, vel_overrides.get(d)) for d in drives]
    return (pd.concat([o.labels for o in out], ignore_index=True),
            pd.concat([o.ego for o in out], ignore_index=True))
