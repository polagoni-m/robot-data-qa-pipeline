"""Quality checks for robot episodes (LeRobot v3 tables) and camera frames.

Every check returns a ``Check`` record; an item passes QC when all of its checks pass.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Check:
    name: str
    passed: bool
    value: float | None = None
    detail: str = ""


@dataclass
class EpisodeQCConfig:
    fps: float = 10.0
    state_dim: int = 11
    action_dim: int = 4
    gap_factor: float = 1.5  # a step longer than gap_factor / fps is a timestamp gap
    # workspace bounds for the absolute TCP target (metres, world frame) and gripper command
    action_low: list[float] = field(default_factory=lambda: [0.15, -0.6, -0.05, 0.0])
    action_high: list[float] = field(default_factory=lambda: [0.95, 0.6, 0.6, 1.0])
    max_step_m: float = 0.08  # largest plausible TCP-target change between consecutive steps (0.8 m/s at 10 Hz)


REQUIRED_COLUMNS = ("observation.state", "action", "timestamp", "frame_index", "episode_index")


def _stack(col: pd.Series) -> np.ndarray:
    return np.stack([np.asarray(v, dtype=np.float64) for v in col.to_numpy()])


def check_episode(df: pd.DataFrame, cfg: EpisodeQCConfig, expected_length: int | None = None) -> list[Check]:
    out: list[Check] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [Check("schema", False, None, f"missing columns {missing}")]
    try:
        state, action = _stack(df["observation.state"]), _stack(df["action"])
        ok = state.shape[1] == cfg.state_dim and action.shape[1] == cfg.action_dim
        out.append(Check("schema", ok, None, f"state {state.shape} action {action.shape}"))
    except Exception as e:  # ragged vectors
        return [Check("schema", False, None, f"ragged vectors: {e}")]

    finite = bool(np.isfinite(state).all() and np.isfinite(action).all())
    n_bad = int((~np.isfinite(state)).any(axis=1).sum() + (~np.isfinite(action)).any(axis=1).sum())
    out.append(Check("finite_values", finite, n_bad, "rows with NaN/inf in state or action"))

    fi = df["frame_index"].to_numpy()
    expected = np.arange(fi.min(), fi.max() + 1) if len(fi) else np.array([])
    dropped = len(set(expected.tolist()) - set(fi.tolist()))
    if expected_length is not None:
        dropped = max(dropped, expected_length - len(df))
    out.append(Check("dropped_frames", dropped == 0, dropped, "missing frame indices / length vs episode metadata"))

    ts = df["timestamp"].to_numpy(dtype=np.float64)
    dts = np.diff(ts)
    non_mono = int((dts <= 0).sum())
    gaps = int((dts > cfg.gap_factor / cfg.fps).sum())
    out.append(Check("timestamp_monotonic", non_mono == 0, non_mono, "non-increasing timestamp steps"))
    out.append(
        Check("timestamp_gaps", gaps == 0, gaps, f"steps longer than {cfg.gap_factor / cfg.fps:.3f}s")
    )

    lo, hi = np.asarray(cfg.action_low), np.asarray(cfg.action_high)
    with np.errstate(invalid="ignore"):
        oor = int(((action < lo) | (action > hi)).any(axis=1).sum())
        jumps = np.linalg.norm(np.diff(action[:, :3], axis=0), axis=1) if len(action) > 1 else np.zeros(0)
        n_jump = int((jumps > cfg.max_step_m).sum())
    out.append(Check("action_range", oor == 0, oor, "rows with action outside workspace bounds"))
    out.append(Check("action_jumps", n_jump == 0, n_jump, f"TCP target steps > {cfg.max_step_m} m"))
    return out


@dataclass
class ImageQCConfig:
    width: int = 1242
    height: int = 375
    min_laplacian_var: float = 50.0  # below: blurred / defocused
    min_mean: float = 15.0  # below: under-exposed / black
    max_mean: float = 240.0  # above: over-exposed / white


def laplacian_var(gray: np.ndarray) -> float:
    import cv2

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def decode_image(data: bytes) -> np.ndarray:
    from PIL import Image

    im = Image.open(io.BytesIO(data))
    im.load()
    return np.asarray(im.convert("RGB"))


def check_image(data: bytes, cfg: ImageQCConfig, seen_hashes: dict[str, str] | None = None,
                uid: str = "", digest: str | None = None) -> tuple[list[Check], np.ndarray | None]:
    out: list[Check] = []
    try:
        rgb = decode_image(data)
    except Exception as e:
        return [Check("decode", False, None, f"{type(e).__name__}: {e}"[:200])], None
    out.append(Check("decode", True))
    h, w = rgb.shape[:2]
    out.append(Check("size", (w, h) == (cfg.width, cfg.height), None, f"{w}x{h}"))
    gray = rgb.mean(axis=2).astype(np.float64)
    lv = laplacian_var(gray.astype(np.uint8))
    out.append(Check("blur", lv >= cfg.min_laplacian_var, lv, "variance of Laplacian"))
    m = float(gray.mean())
    out.append(Check("exposure", cfg.min_mean <= m <= cfg.max_mean, m, "mean grey level"))
    if seen_hashes is not None and digest is not None:
        dup_of = seen_hashes.get(digest)
        out.append(Check("duplicate", dup_of is None, None, f"same bytes as {dup_of}" if dup_of else ""))
        seen_hashes.setdefault(digest, uid)
    return out, rgb


def decode_video_frames(path: str) -> tuple[int, list[int]]:
    """Decode every frame of a video file; returns (decoded frame count, indices of frames that failed).

    Frames are identified by presentation timestamp so a frame that fails to decode shows up as a
    missing index rather than shifting the ones after it.
    """
    import av

    container = av.open(path)
    st = container.streams.video[0]
    rate = float(st.average_rate)
    tb = float(st.time_base)
    seen = set()
    n_expected = st.frames
    for packet in container.demux(st):
        try:
            for frame in packet.decode():
                seen.add(int(round(frame.pts * tb * rate)))
        except av.error.FFmpegError:
            continue
    container.close()
    if not n_expected:
        n_expected = max(seen) + 1 if seen else 0
    missing = sorted(set(range(n_expected)) - seen)
    return len(seen), missing
