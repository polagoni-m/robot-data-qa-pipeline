"""Controlled fault injection into copies of episodes and frames, to measure what QC catches."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

# fault name -> the QC check expected to flag it
EPISODE_FAULTS = {
    "drop_frames": "dropped_frames",
    "timestamp_gap": "timestamp_gaps",
    "timestamp_backwards": "timestamp_monotonic",
    "action_spike": "action_range",
    "nan_state": "finite_values",
}
IMAGE_FAULTS = {
    "truncated_file": "decode",
    "wrong_size": "size",
    "blur": "blur",
    "black_frame": "exposure",
    "duplicate_frame": "duplicate",
}


def inject_episode(df: pd.DataFrame, fault: str, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    n = len(df)
    k = int(rng.integers(n // 4, 3 * n // 4))
    if fault == "drop_frames":
        return df.drop(index=[k, k + 1, k + 2]).reset_index(drop=True)
    if fault == "timestamp_gap":
        df.loc[k:, "timestamp"] = df.loc[k:, "timestamp"] + 0.5
        return df
    if fault == "timestamp_backwards":
        ts = df["timestamp"].to_numpy().copy()
        ts[k], ts[k + 1] = ts[k + 1], ts[k]
        df["timestamp"] = ts
        return df
    if fault == "action_spike":
        a = [np.asarray(v, dtype=np.float32).copy() for v in df["action"]]
        a[k][2] = 1.5  # TCP target 1.5 m above the table
        df["action"] = a
        return df
    if fault == "nan_state":
        s = [np.asarray(v, dtype=np.float32).copy() for v in df["observation.state"]]
        s[k][4] = np.nan
        df["observation.state"] = s
        return df
    raise ValueError(fault)


def inject_image(data: bytes, fault: str, rng: np.random.Generator, other: bytes | None = None) -> bytes:
    if fault == "truncated_file":
        return data[: len(data) // 3]
    if fault == "duplicate_frame":
        assert other is not None
        return other
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if fault == "wrong_size":
        im = im.resize((im.width // 2, im.height // 2))
    elif fault == "blur":
        im = im.filter(ImageFilter.GaussianBlur(radius=4))
    elif fault == "black_frame":
        im = Image.fromarray((np.asarray(im).astype(np.float32) * 0.04).astype(np.uint8))
    else:
        raise ValueError(fault)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()
