"""KITTI-derived reference masks from LiDAR returns inside the annotated 3D boxes.

KITTI raw has no instance masks. For each object that P12 scores as a reference box (car / pedestrian /
cyclist, >= 25 px tall, occlusion <= 1, truncation <= 1) the reference mask is built as:

1. Velodyne points of the same frame that fall inside the tracklet's 3D box (box frame |x| <= l/2,
   |y| <= w/2, ground_margin <= z <= h; the bottom ``ground_margin`` metres are dropped as ground returns);
2. projected into camera 2 with the KITTI calibration (the same projection as P12's reference boxes);
3. filled as the convex hull of those image points;
4. minus the hulls of all nearer objects (any tracklet type), so an occluded part is not claimed.

Objects with fewer than ``min_points`` returns are skipped. This is an approximation of the silhouette:
the hull fills concave parts (e.g. between a cyclist's wheels), the bottom few centimetres are missing,
and LiDAR and camera see the object from slightly different positions. Nothing was drawn by a person.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..kitti import CLASS_MAP, NEAR_CLASS, Calib, box_corners, drive_dir, parse_tracklets, project_box


def load_velo(path: str | Path) -> np.ndarray:
    return np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)


def points_in_box(pts: np.ndarray, tx: float, ty: float, tz: float, yaw: float, l: float, w: float, h: float,
                  ground_margin: float = 0.15) -> np.ndarray:
    """Boolean mask of points inside the 3D box (pose = bottom centre + yaw about z, velodyne frame)."""
    d = pts - np.array([tx, ty, tz])
    c, s = np.cos(yaw), np.sin(yaw)
    x = c * d[:, 0] + s * d[:, 1]
    y = -s * d[:, 0] + c * d[:, 1]
    z = d[:, 2]
    return (np.abs(x) <= l / 2) & (np.abs(y) <= w / 2) & (z >= ground_margin) & (z <= h)


def hull_mask(uv: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    import cv2

    m = np.zeros(hw, np.uint8)
    if len(uv) >= 3:
        hull = cv2.convexHull(np.round(uv).astype(np.int32).reshape(-1, 1, 2))
        cv2.fillConvexPoly(m, hull, 1)
    return m.astype(bool)


def mask_box(m: np.ndarray) -> list[float] | None:
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


@dataclass
class RefObject:
    cls: str
    kitti_type: str
    cuboid_box: list[float]  # P12 reference box: image rectangle of the projected 3D box
    mask: np.ndarray  # [H, W] bool
    tight_box: list[float]  # bounding box of the mask
    n_points: int
    depth: float


def frame_objects(tracklets, calib: Calib, frame: int, pts: np.ndarray, hw: tuple[int, int],
                  min_height: float = 25.0, max_occlusion: int = 1, max_truncation: int = 1,
                  ground_margin: float = 0.15, min_points: int = 30) -> list[RefObject]:
    H, W = hw
    cand = []
    for t in tracklets:
        k = frame - t.first_frame
        if k < 0 or k >= len(t.poses):
            continue
        tx, ty, tz, _, _, rz = t.poses[k]
        occ, trunc = int(t.occlusion[k]), int(t.truncation[k])
        if trunc >= 2:
            continue
        b = project_box(calib, box_corners(tx, ty, tz, rz, t.l, t.w, t.h))
        if b is None:
            continue
        inside = points_in_box(pts, tx, ty, tz, rz, t.l, t.w, t.h, ground_margin)
        uv, depth = calib.velo_to_image(pts[inside])
        ok = (depth > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        uv = uv[ok]
        cls = CLASS_MAP.get(t.object_type)
        evaluated = cls is not None and not ((b[3] - b[1]) < min_height or occ > max_occlusion
                                             or trunc > max_truncation)
        _, cdepth = calib.velo_to_image(np.array([[tx, ty, tz + t.h / 2]]))
        cand.append((float(cdepth[0]), t.object_type, cls or NEAR_CLASS.get(t.object_type), b, uv, evaluated))
    cand.sort(key=lambda c: c[0])  # nearest first
    occupied = np.zeros(hw, bool)
    out = []
    for depth, ktype, cls, b, uv, evaluated in cand:
        m = hull_mask(uv, hw) & ~occupied
        occupied |= hull_mask(uv, hw)
        if evaluated and len(uv) >= min_points and m.any():
            out.append(RefObject(cls, ktype, [float(v) for v in b], m, mask_box(m), int(len(uv)), depth))
    return out


class KittiMaskSource:
    """Caches tracklets and calibration per drive; returns (image path, reference objects) per frame id."""

    def __init__(self, kitti_root: str | Path, ref_cfg: dict, ground_margin: float, min_points: int):
        self.root = Path(kitti_root)
        self.ref_cfg = ref_cfg
        self.ground_margin = ground_margin
        self.min_points = min_points
        self._tr: dict[str, list] = {}
        self._calib: dict[str, Calib] = {}

    def image_path(self, fid: str) -> Path:
        drive, idx = fid.split("/")
        return drive_dir(self.root, drive) / "image_02" / "data" / f"{int(idx):010d}.png"

    def objects(self, fid: str, hw: tuple[int, int]) -> list[RefObject]:
        drive, idx = fid.split("/")
        d = drive_dir(self.root, drive)
        if drive not in self._tr:
            self._tr[drive] = parse_tracklets(d / "tracklet_labels.xml")
            self._calib[drive] = Calib.from_date_dir(d.parent)
        pts = load_velo(d / "velodyne_points" / "data" / f"{int(idx):010d}.bin")
        return frame_objects(self._tr[drive], self._calib[drive], int(idx), pts, hw,
                             self.ref_cfg["min_height_px"], self.ref_cfg["max_occlusion"],
                             self.ref_cfg["max_truncation"], self.ground_margin, self.min_points)
