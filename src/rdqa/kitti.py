"""KITTI raw recordings: frame listing and 2D reference boxes from the 3D tracklet annotations.

The KITTI raw drives ship 3D tracklets (``tracklet_labels.xml``) rather than 2D boxes. The reference
2D boxes used here are the image-plane bounding rectangles of the projected 3D boxes (camera 2,
rectified), clipped to the image. They are looser than hand-drawn tight 2D boxes for objects seen at
an angle, which is why matching uses IoU 0.5 and why this is listed as a limitation in the README.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

IMG_W, IMG_H = 1242, 375

# KITTI tracklet type -> evaluated class; everything else becomes an "ignore" region
CLASS_MAP = {"Car": "car", "Pedestrian": "pedestrian", "Cyclist": "cyclist"}
# types that look like an evaluated class (a detection of that class on them is neither TP nor FP);
# Misc maps to None and so is ignored for no class
NEAR_CLASS = {"Van": "car", "Truck": "car", "Tram": "car", "Person (sitting)": "pedestrian", "Misc": None}


@dataclass
class Tracklet:
    object_type: str
    h: float
    w: float
    l: float
    first_frame: int
    poses: np.ndarray  # [M, 6] tx ty tz rx ry rz (velodyne frame, box bottom centre)
    occlusion: np.ndarray  # [M]
    truncation: np.ndarray  # [M]


def parse_tracklets(path: str | Path) -> list[Tracklet]:
    root = ET.parse(str(path)).getroot().find("tracklets")
    out = []
    for item in root.findall("item"):
        poses, occ, trunc = [], [], []
        for p in item.find("poses").findall("item"):
            poses.append([float(p.find(k).text) for k in ("tx", "ty", "tz", "rx", "ry", "rz")])
            occ.append(int(p.find("occlusion").text))
            trunc.append(int(p.find("truncation").text))
        out.append(
            Tracklet(
                object_type=item.find("objectType").text,
                h=float(item.find("h").text),
                w=float(item.find("w").text),
                l=float(item.find("l").text),
                first_frame=int(item.find("first_frame").text),
                poses=np.asarray(poses, dtype=np.float64).reshape(-1, 6),
                occlusion=np.asarray(occ, dtype=np.int64),
                truncation=np.asarray(trunc, dtype=np.int64),
            )
        )
    return out


def _read_calib_file(path: Path) -> dict[str, np.ndarray]:
    out = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        try:
            out[k.strip()] = np.array([float(x) for x in v.split()], dtype=np.float64)
        except ValueError:
            continue
    return out


@dataclass
class Calib:
    P2: np.ndarray  # 3x4
    R0: np.ndarray  # 4x4
    Tr: np.ndarray  # 4x4 velo -> cam0

    @classmethod
    def from_date_dir(cls, d: Path) -> Calib:
        c2c = _read_calib_file(d / "calib_cam_to_cam.txt")
        v2c = _read_calib_file(d / "calib_velo_to_cam.txt")
        P2 = c2c["P_rect_02"].reshape(3, 4)
        R0 = np.eye(4)
        R0[:3, :3] = c2c["R_rect_00"].reshape(3, 3)
        Tr = np.eye(4)
        Tr[:3, :3] = v2c["R"].reshape(3, 3)
        Tr[:3, 3] = v2c["T"]
        return cls(P2=P2, R0=R0, Tr=Tr)

    def velo_to_image(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project [N,3] velodyne points; returns ([N,2] pixel coords, [N] depth in camera frame)."""
        h = np.hstack([pts, np.ones((len(pts), 1))])
        cam = (self.R0 @ self.Tr @ h.T)  # 4xN rectified camera coords
        img = self.P2 @ cam
        depth = img[2]
        uv = (img[:2] / np.maximum(depth, 1e-6)).T
        return uv, cam[2]


def box_corners(tx: float, ty: float, tz: float, yaw: float, l: float, w: float, h: float) -> np.ndarray:
    x = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    y = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    z = np.array([0, 0, 0, 0, h, h, h, h], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    xr = c * x - s * y + tx
    yr = s * x + c * y + ty
    return np.stack([xr, yr, z + tz], axis=1)


def project_box(calib: Calib, corners: np.ndarray) -> list[float] | None:
    uv, depth = calib.velo_to_image(corners)
    if np.any(depth < 0.5):  # partly behind the camera: skip, too unreliable
        return None
    x1, y1 = uv.min(axis=0)
    x2, y2 = uv.max(axis=0)
    x1, x2 = np.clip([x1, x2], 0, IMG_W - 1)
    y1, y2 = np.clip([y1, y2], 0, IMG_H - 1)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [float(x1), float(y1), float(x2), float(y2)]


@dataclass
class RefBox:
    box: list[float]  # x1 y1 x2 y2 pixels
    cls: str | None  # evaluated class, or None for ignore-only
    kitti_type: str
    ignore: bool
    occlusion: int
    truncation: int

    def to_dict(self) -> dict:
        return {
            "box": [round(v, 2) for v in self.box],
            "cls": self.cls,
            "kitti_type": self.kitti_type,
            "ignore": self.ignore,
            "occlusion": self.occlusion,
            "truncation": self.truncation,
        }


def reference_boxes(
    tracklets: list[Tracklet],
    calib: Calib,
    frame: int,
    min_height: float = 25.0,
    max_occlusion: int = 1,
    max_truncation: int = 1,
) -> list[RefBox]:
    """2D reference boxes for one raw frame index.

    Evaluated classes (car/pedestrian/cyclist) that are too small, too occluded or too truncated are
    kept as ignore regions, as are look-alike types (van, truck, tram -> car; sitting person ->
    pedestrian). Misc boxes get class None, so they suppress no class: a detection on a Misc
    object counts as a false positive (as in the KITTI devkit, where only DontCare is ignored).
    """
    out: list[RefBox] = []
    for t in tracklets:
        k = frame - t.first_frame
        if k < 0 or k >= len(t.poses):
            continue
        tx, ty, tz, _, _, rz = t.poses[k]
        occ, trunc = int(t.occlusion[k]), int(t.truncation[k])
        if trunc >= 2:  # out of image or behind
            continue
        b = project_box(calib, box_corners(tx, ty, tz, rz, t.l, t.w, t.h))
        if b is None:
            continue
        cls = CLASS_MAP.get(t.object_type)
        if cls is None:
            out.append(RefBox(b, NEAR_CLASS.get(t.object_type), t.object_type, True, occ, trunc))
            continue
        hard = (b[3] - b[1]) < min_height or occ > max_occlusion or trunc > max_truncation
        out.append(RefBox(b, cls, t.object_type, hard, occ, trunc))
    return out


def parse_timestamps(path: Path) -> list[float]:
    out = []
    for line in path.read_text().rstrip("\n").split("\n"):
        line = line.strip()
        if not line:
            out.append(float("nan"))
            continue
        day, t = line.split(" ")
        hms, frac = t.split(".")
        dt = datetime.strptime(f"{day} {hms}", "%Y-%m-%d %H:%M:%S")
        out.append(dt.timestamp() + float("0." + frac))
    return out


@dataclass
class KittiFrame:
    drive: str
    index: int
    path: Path
    timestamp: float

    @property
    def frame_id(self) -> str:
        return f"{self.drive}/{self.index:010d}"


def drive_dir(root: Path, drive: str) -> Path:
    return Path(root) / drive[:10] / drive


def list_frames(root: Path, drive: str) -> list[KittiFrame]:
    d = drive_dir(root, drive)
    ts = parse_timestamps(d / "image_02" / "timestamps.txt")
    frames = []
    for p in sorted((d / "image_02" / "data").glob("*.png")):
        idx = int(p.stem)
        frames.append(KittiFrame(drive, idx, p, ts[idx] if idx < len(ts) else float("nan")))
    return frames
