"""Sample sources: KITTI raw frames (camera + LiDAR + calib + labels + QC), LeRobot frames (two
cameras + state + action + task + QC), and tiny synthetic samples for tests.

All sources yield schema-v1 samples in a fixed order with keys ``<dataset>/<group>/<index>`` and fill
a ``lineage`` dict (source file digests, P12 object keys, DVC hashes) as they go.
Source paths are recorded relative to the source root (``$RDQA_KITTI_ROOT`` / ``$RDQA_LEROBOT_ROOT``).
"""

from __future__ import annotations

import hashlib
import io
import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .schema import dumps

SPLIT_ORDER = ("train", "val", "eval", "test", "newsite")


def npy_bytes(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
    return buf.getvalue()


def _num(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class _Digest:
    """Order-independent digest of (relative path, sha256) pairs."""

    def __init__(self):
        self.items: list[str] = []

    def add(self, rel: str, sha: str) -> None:
        self.items.append(f"{rel} {sha}")

    def result(self) -> dict:
        return {"files": len(self.items), "sha256": _sha("\n".join(sorted(self.items)).encode())}


# --------------------------------------------------------------------------- KITTI
def kitti_drive_splits(params: dict) -> dict[str, str]:
    k = params["kitti"]
    out = {}
    for split, key in (("train", "train_drives"), ("eval", "eval_drives"), ("newsite", "newsite_drives")):
        for d in k[key]:
            out[d] = split
    return out


def kitti_samples(root: Path, drive_split: dict[str, str], lineage: dict, ref_params: dict,
                  autolabels: dict | None = None, qc_params: dict | None = None,
                  max_per_drive: int | None = None) -> Iterator[dict]:
    from .. import kitti
    from ..qc import ImageQCConfig, check_image

    root = Path(root)
    qcfg = ImageQCConfig(**(qc_params or {}))
    seen: dict[str, str] = {}
    lin_drives = lineage.setdefault("drives", {})
    calib_cache: dict[str, dict] = {}
    order = sorted(drive_split, key=lambda d: (SPLIT_ORDER.index(drive_split[d]), d))
    for drive in order:
        split = drive_split[drive]
        date = drive[:10]
        ddir = kitti.drive_dir(root, drive)
        calib = kitti.Calib.from_date_dir(root / date)
        if date not in calib_cache:
            calib_cache[date] = {
                "P2": calib.P2.tolist(), "R0_rect": calib.R0[:3, :3].tolist(), "Tr_velo_to_cam": calib.Tr[:3].tolist()}
            for cf in ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt"):
                lineage.setdefault("calib", {})[f"{date}/{cf}"] = _sha((root / date / cf).read_bytes())
        calib_json = dumps(calib_cache[date])
        trk_bytes = (ddir / "tracklet_labels.xml").read_bytes()
        tracks = kitti.parse_tracklets(ddir / "tracklet_labels.xml")
        dig_img, dig_velo = _Digest(), _Digest()
        n_frames = n_no_lidar = n_qc_fail = 0
        frames = kitti.list_frames(root, drive)[: max_per_drive or None]
        for f in frames:
            rel_img = f"{date}/{drive}/image_02/data/{f.index:010d}.png"
            img = f.path.read_bytes()
            img_sha = _sha(img)
            dig_img.add(rel_img, img_sha)
            uid = f.frame_id
            checks, _ = check_image(img, qcfg, seen, uid, img_sha)
            velo = ddir / "velodyne_points" / "data" / f"{f.index:010d}.bin"
            sample = {"__key__": f"kitti/{drive}/{f.index:010d}", "image.png": img, "calib.json": calib_json}
            rel_velo, velo_sha = None, None
            if velo.exists():
                raw = velo.read_bytes()
                velo_sha = _sha(raw)
                rel_velo = f"{date}/{drive}/velodyne_points/data/{f.index:010d}.bin"
                dig_velo.add(rel_velo, velo_sha)
                sample["lidar.npy"] = npy_bytes(np.frombuffer(raw, dtype=np.float32).reshape(-1, 4))
            else:
                n_no_lidar += 1
            boxes2d = kitti.reference_boxes(tracks, calib, f.index, ref_params["min_height_px"],
                                            ref_params["max_occlusion"], ref_params["max_truncation"])
            boxes3d = []
            for tid, t in enumerate(tracks):
                k = f.index - t.first_frame
                if 0 <= k < len(t.poses):
                    tx, ty, tz, _, _, rz = (float(v) for v in t.poses[k])
                    boxes3d.append({"track_id": tid, "type": t.object_type, "h": t.h, "w": t.w, "l": t.l,
                                    "x": tx, "y": ty, "z": tz, "yaw": rz, "occlusion": int(t.occlusion[k]),
                                    "truncation": int(t.truncation[k])})
            al = (autolabels or {}).get(uid)
            sample["labels.json"] = dumps({
                "boxes_2d": [b.to_dict() for b in boxes2d], "boxes_3d": boxes3d, "boxes_3d_frame": "velodyne",
                "autolabels_2d": [{"cls": a["cls"], "box": [round(v, 2) for v in a["box"]],
                                   "score": round(a["score"], 4)} for a in al] if al is not None else None})
            flags = {c.name: bool(c.passed) for c in checks}
            flags["lidar_present"] = velo.exists()
            values = {c.name: round(float(c.value), 3) for c in checks if c.value is not None}
            passed = all(flags.values())
            n_qc_fail += not passed
            sample["meta.json"] = dumps({
                "schema_version": 1, "dataset": "kitti", "key": sample["__key__"], "split": split, "group": drive,
                "index": f.index, "timestamp": _num(f.timestamp),
                "qc": {"passed": passed, "flags": flags, "values": values},
                "source": {"image": rel_img, "image_sha256": img_sha, "lidar": rel_velo, "lidar_sha256": velo_sha,
                           "tracklets": f"{date}/{drive}/tracklet_labels.xml"},
                "p12_object_key": f"kitti/{drive}/{f.index:010d}.png"})
            n_frames += 1
            yield sample
        lin_drives[drive] = {"split": split, "frames": n_frames, "frames_without_lidar": n_no_lidar,
                             "qc_failed": n_qc_fail, "images": dig_img.result(), "velodyne": dig_velo.result(),
                             "tracklets_sha256": _sha(trk_bytes)}


# --------------------------------------------------------------------------- LeRobot
def lerobot_split(episode: int, val_pct: int = 10, test_pct: int = 10) -> str:
    h = int(hashlib.sha256(f"episode_{episode:06d}".encode()).hexdigest(), 16) % 100
    return "test" if h < test_pct else "val" if h < test_pct + val_pct else "train"


def _iter_video_png(path: Path) -> Iterator[tuple[int, bytes]]:
    """(frame index, PNG bytes) for every frame that decodes; failed frames are skipped (their index
    is missing), identified by presentation timestamp as in ``rdqa.qc.decode_video_frames``."""
    import av
    import cv2

    c = av.open(str(path))
    st = c.streams.video[0]
    rate, tb = float(st.average_rate), float(st.time_base)
    try:
        for packet in c.demux(st):
            try:
                frames = packet.decode()
            except av.error.FFmpegError:
                continue
            for fr in frames:
                ok, png = cv2.imencode(".png", fr.to_ndarray(format="bgr24"))
                assert ok
                yield int(round(fr.pts * tb * rate)), png.tobytes()
    finally:
        c.close()


class _Aligned:
    def __init__(self, it: Iterator[tuple[int, bytes]]):
        self.it, self.cur, self.done = it, None, False

    def get(self, i: int) -> bytes | None:
        while not self.done and (self.cur is None or self.cur[0] < i):
            try:
                self.cur = next(self.it)
            except StopIteration:
                self.done = True
        return self.cur[1] if self.cur is not None and self.cur[0] == i else None


def lerobot_samples(root: Path, lineage: dict, max_episodes: int | None = None) -> Iterator[dict]:
    from ..ingest import load_lerobot
    from ..qc import EpisodeQCConfig, check_episode

    root = Path(root)
    info, data, eps, extra = load_lerobot(root)
    fps = float(info["fps"])
    cfg = EpisodeQCConfig(fps=fps)
    data = data.sort_values("index").reset_index(drop=True)
    eps = eps.sort_values("episode_index").reset_index(drop=True)
    if max_episodes:
        eps = eps.iloc[:max_episodes]
    cams = {"front": "observation.images.front", "wrist": "observation.images.wrist"}
    vids, gens = {}, {}
    for cam, vk in cams.items():
        rel = f"videos/{vk}/chunk-000/file-000.mp4"
        vids[cam] = rel
        gens[cam] = _Aligned(_iter_video_png(root / rel))
    src = lineage.setdefault("files", {})
    for rel in ["meta/info.json", "meta/episodes/chunk-000/file-000.parquet", "data/chunk-000/file-000.parquet",
                "meta/vlam_episodes.jsonl", *vids.values()]:
        if (root / rel).exists():
            src[rel] = _sha((root / rel).read_bytes())
    state = np.stack(data["observation.state"].to_numpy()).astype(np.float32)
    action = np.stack(data["action"].to_numpy()).astype(np.float32)
    n_missing = {"front": 0, "wrist": 0}
    split_counts: dict[str, int] = {}
    for _, row in eps.iterrows():
        ep = int(row["episode_index"])
        lo, hi = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        df = data.iloc[lo:hi]
        assert (df["episode_index"] == ep).all(), f"episode {ep} rows not contiguous"
        ep_checks = {f"episode.{c.name}": bool(c.passed) for c in check_episode(df, cfg, int(row["length"]))}
        ex = extra.get(ep, {})
        task = ex.get("instruction") or (list(row["tasks"])[0] if len(row["tasks"]) else None)
        labels = dumps({"task": task, "skill": ex.get("skill"), "args": ex.get("args")})
        split = lerobot_split(ep)
        group = f"episode_{ep:06d}"
        split_counts[split] = split_counts.get(split, 0) + 1
        for i in range(lo, hi):
            r = data.iloc[i]
            s = {"__key__": f"lerobot/{group}/{int(r['frame_index']):06d}", "labels.json": labels,
                 "state.npy": npy_bytes(state[i]), "action.npy": npy_bytes(action[i])}
            flags = dict(ep_checks)
            for cam in cams:
                png = gens[cam].get(i)
                flags[f"{cam}_decode"] = png is not None
                if png is not None:
                    s[f"{cam}.png"] = png
                else:
                    n_missing[cam] += 1
            s["meta.json"] = dumps({
                "schema_version": 1, "dataset": "lerobot", "key": s["__key__"], "split": split, "group": group,
                "episode_index": ep, "frame_index": int(r["frame_index"]), "global_index": i,
                "timestamp": _num(float(r["timestamp"])),
                "qc": {"passed": all(flags.values()), "flags": flags},
                "source": {"data": "data/chunk-000/file-000.parquet", "row": i, "video_front": vids["front"],
                           "video_wrist": vids["wrist"], "video_frame": i},
                "p12_object_key": f"lerobot/{root.name}/episodes/episode_{ep:06d}.parquet"})
            yield s
    lineage["episodes"] = int(len(eps))
    lineage["episodes_per_split"] = dict(sorted(split_counts.items()))
    lineage["frames_without_image"] = n_missing
    lineage["split_rule"] = "sha256('episode_%06d') % 100: <10 test, <20 val, else train"


# --------------------------------------------------------------------------- synthetic (tests / CI)
def synthetic_samples(n_groups: int = 6, per_group: int = 5, hw: tuple[int, int] = (16, 32), n_points: int = 64,
                      seed: int = 0, splits: tuple[str, ...] = ("train", "train", "train", "train", "val", "test"),
                      drop_lidar_every: int = 7, schema_version: int = 1) -> Iterator[dict]:
    import cv2

    from .schema import to_version

    rng = np.random.default_rng(seed)
    k = 0
    for g in range(n_groups):
        group = f"g{g:03d}"
        split = splits[g % len(splits)]
        for i in range(per_group):
            img = rng.integers(0, 255, size=(*hw, 3), dtype=np.uint8)
            ok, png = cv2.imencode(".png", img)
            s = {"__key__": f"synthetic/{group}/{i:06d}", "image.png": png.tobytes()}
            if drop_lidar_every and (k % drop_lidar_every) != drop_lidar_every - 1:
                s["lidar.npy"] = npy_bytes(rng.normal(size=(n_points, 4)).astype(np.float32))
            s["labels.json"] = dumps({"boxes_2d": [{"cls": "car", "box": [1.0, 2.0, 10.0, 12.0]}], "n": k})
            s["meta.json"] = dumps({"schema_version": 1, "dataset": "synthetic", "key": s["__key__"], "split": split,
                                    "group": group, "index": i, "qc": {"passed": True, "flags": {}}})
            k += 1
            yield to_version(s, schema_version, compute_qc=True) if schema_version != 1 else s
