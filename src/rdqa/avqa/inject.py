"""Seeded label-error injector for tracked 3D labels.

Every error goes into its own track (no track receives two errors), at interior frames, so the ground
truth is unambiguous. The ground-truth unit is one label row ``(drive, track_id, frame)`` in the
corrupted copy; for each type the rows listed below are the ones a perfect check should flag.

==============  =====================================================  ===============================
error type      what is changed                                        ground-truth rows
==============  =====================================================  ===============================
class_flip      class of 1 frame -> a confusable class (Car->Van, ...)  that frame
size_jump       l, w, h of a run of 1-3 frames scaled by 1 +- U(5%, 50%) the run
track_gap       a run of 1-3 interior frames deleted                   the first frame after the gap
id_switch       track split: frames >= f get a new track id            first frame of the new id
teleport        world (and ego) position of 1 frame shifted U(0.3, 8) m that frame
heading_flip    yaw of 1 frame rotated by U(90, 180) deg               that frame
duplicate       3-8 frames copied to a new track id, offset U(5, 100) cm the copied rows
==============  =====================================================  ===============================

Magnitudes are drawn from wide ranges on purpose: some errors are below the check thresholds, so the
recall per magnitude bin shows where each check stops seeing them. ``magnitude`` in the ground truth is
the relative size change, the offset in metres or the heading error in degrees.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .labels3d import wrap_angle

ERROR_TYPES = ["class_flip", "size_jump", "track_gap", "id_switch", "teleport", "heading_flip", "duplicate"]
CONFUSABLE = {"Car": "Van", "Van": "Car", "Truck": "Van", "Tram": "Truck", "Pedestrian": "Cyclist",
              "Cyclist": "Pedestrian", "Person (sitting)": "Pedestrian", "Misc": "Car"}
MIN_TRACK_LEN = 8


def inject_errors(labels: pd.DataFrame, n_per_type: int, seed: int,
                  types: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (corrupted copy, ground truth: error_type, drive, track_id, frame, detail, magnitude)."""
    types = types or ERROR_TYPES
    rng = np.random.default_rng(seed)
    df = labels.sort_values(["drive", "track_id", "frame"]).reset_index(drop=True).copy()
    df["track_id"] = df["track_id"].astype(int)
    lens = df.groupby(["drive", "track_id"]).size()
    eligible = [k for k, n in lens.items() if n >= MIN_TRACK_LEN]
    need = n_per_type * len(types)
    if len(eligible) < need:
        raise ValueError(f"only {len(eligible)} tracks with >= {MIN_TRACK_LEN} frames, need {need}")
    order = rng.permutation(len(eligible))[:need]
    picks = [eligible[i] for i in order]
    next_id = {d: int(g.max()) + 1 for d, g in df.groupby("drive")["track_id"]}

    gt: list[tuple] = []
    drop_idx: list[int] = []
    new_rows: list[pd.DataFrame] = []
    for k, (drive, tid) in enumerate(picks):
        etype = types[k // n_per_type]
        idx = df.index[(df["drive"] == drive) & (df["track_id"] == tid)].to_numpy()  # sorted by frame
        n = len(idx)
        i = int(rng.integers(2, n - 2))  # interior position, >= 2 frames from each end
        row = idx[i]
        if etype == "class_flip":
            old = df.at[row, "cls"]
            df.at[row, "cls"] = CONFUSABLE.get(old, "Car")
            gt.append((etype, drive, tid, int(df.at[row, "frame"]), f"{old}->{df.at[row, 'cls']}", np.nan))
        elif etype == "size_jump":
            run = int(rng.integers(1, 4))
            run = min(run, n - 2 - i)
            rel = rng.uniform(0.05, 0.5)
            f = 1 + rel if rng.random() < 0.5 else 1 - rel
            for r in idx[i:i + run]:
                for c in ("l", "w", "h"):
                    df.at[r, c] = df.at[r, c] * f
                gt.append((etype, drive, tid, int(df.at[r, "frame"]), f"scale={f:.3f}", rel))
        elif etype == "track_gap":
            run = int(rng.integers(1, 4))
            run = min(run, n - 2 - i)
            drop_idx += list(idx[i:i + run])
            gt.append((etype, drive, tid, int(df.at[idx[i + run], "frame"]), f"deleted {run} frame(s)", float(run)))
        elif etype == "id_switch":
            i = int(rng.integers(3, n - 2))
            nid = next_id[drive]
            next_id[drive] += 1
            df.loc[idx[i:], "track_id"] = nid
            gt.append((etype, drive, nid, int(df.at[idx[i], "frame"]), f"split from track {tid}", np.nan))
        elif etype == "teleport":
            mag = rng.uniform(0.3, 8.0)
            ang = rng.uniform(-np.pi, np.pi)
            dxw, dyw = mag * np.cos(ang), mag * np.sin(ang)
            ey = df.at[row, "ego_yaw"]
            df.at[row, "xw"] += dxw
            df.at[row, "yw"] += dyw
            df.at[row, "x"] += np.cos(ey) * dxw + np.sin(ey) * dyw
            df.at[row, "y"] += -np.sin(ey) * dxw + np.cos(ey) * dyw
            gt.append((etype, drive, tid, int(df.at[row, "frame"]), f"offset={mag:.2f}m", mag))
        elif etype == "heading_flip":
            deg = rng.uniform(90.0, 180.0)
            dyaw = np.radians(deg) * (1 if rng.random() < 0.5 else -1)
            df.at[row, "yaw"] = float(wrap_angle(df.at[row, "yaw"] + dyaw))
            df.at[row, "yaww"] = float(wrap_angle(df.at[row, "yaww"] + dyaw))
            gt.append((etype, drive, tid, int(df.at[row, "frame"]), f"yaw{np.degrees(dyaw):+.1f}deg", deg))
        elif etype == "duplicate":
            run = int(rng.integers(3, 9))
            run = min(run, n - i)
            cp = df.loc[idx[i:i + run]].copy()
            nid = next_id[drive]
            next_id[drive] += 1
            off = rng.uniform(0.05, 1.0)
            ang = rng.uniform(-np.pi, np.pi)
            dxw, dyw = off * np.cos(ang), off * np.sin(ang)
            ey = cp["ego_yaw"].to_numpy()
            cp["xw"] += dxw
            cp["yw"] += dyw
            cp["x"] += np.cos(ey) * dxw + np.sin(ey) * dyw
            cp["y"] += -np.sin(ey) * dxw + np.cos(ey) * dyw
            cp["track_id"] = nid
            new_rows.append(cp)
            gt += [(etype, drive, nid, int(f), f"copy of track {tid}, offset={off:.2f}m", off)
                   for f in cp["frame"]]
        else:
            raise ValueError(etype)

    out = df.drop(index=drop_idx)
    if new_rows:
        out = pd.concat([out] + new_rows, ignore_index=True)
    out = out.sort_values(["drive", "track_id", "frame"]).reset_index(drop=True)
    gtdf = pd.DataFrame(gt, columns=["error_type", "drive", "track_id", "frame", "detail", "magnitude"])
    return out, gtdf
