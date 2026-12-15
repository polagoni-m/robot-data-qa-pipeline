"""Automatic scenario tagger for KITTI raw drives (taxonomy: configs/scenario_taxonomy.yaml).

Object kinematics
-----------------
* Object world velocity: central difference of the world-frame box centre over time within the track
  (``np.gradient``; one-sided at the track ends). Ego world velocity: the same on the ego trajectory.
* Relative velocity in the current ego frame: ``v_rel = R(ego_yaw)^T (v_obj - v_ego)``.
  ``v_rel[0] < 0`` means the longitudinal gap is shrinking.
* Ego path corridor: a circular arc with curvature ``k = yaw_rate / speed`` (straight when the ego
  moves slower than 1 m/s); an object is in the corridor when its lateral offset from the arc,
  ``y - k x^2 / 2``, is within ``corridor_half_width`` and ``x > 0``.
* Longitudinal TTC (objects ahead inside the ego corridor):
  ``gap = x - l/2 - front_offset`` and ``TTC = gap / closing_speed`` with ``closing_speed = -v_rel[0]``,
  defined only when ``closing_speed >= min_closing_speed``; otherwise the object is ``not_closing``.
  This is a constant-velocity TTC along the ego x axis; it ignores the objects' lateral motion.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .labels3d import wrap_angle

DEFAULT_TAXONOMY = Path(__file__).resolve().parents[3] / "configs" / "scenario_taxonomy.yaml"


def load_taxonomy(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_TAXONOMY) as f:
        return yaml.safe_load(f)


def _bin(values: np.ndarray, edges: list[float], labels: list[str]) -> np.ndarray:
    idx = np.digitize(values, edges[1:], right=False)
    return np.asarray(labels, dtype=object)[np.clip(idx, 0, len(labels) - 1)]


def object_kinematics(labels: pd.DataFrame, ego: pd.DataFrame, tax: dict) -> pd.DataFrame:
    """Adds world velocity, ego-frame relative velocity, range, gap, TTC and the object attributes."""
    df = labels.sort_values(["drive", "track_id", "frame"]).reset_index(drop=True).copy()
    vx = np.zeros(len(df))
    vy = np.zeros(len(df))
    for _, idx in df.groupby(["drive", "track_id"]).indices.items():
        if len(idx) < 2:
            continue
        t = df["t"].to_numpy()[idx]
        vx[idx] = np.gradient(df["xw"].to_numpy()[idx], t)
        vy[idx] = np.gradient(df["yw"].to_numpy()[idx], t)
    df["vxw"], df["vyw"] = vx, vy
    df["speed"] = np.hypot(vx, vy)
    df = df.merge(ego[["drive", "frame", "vxw", "vyw", "speed", "yaw_rate", "acc_fwd"]]
                  .rename(columns={"vxw": "ego_vxw", "vyw": "ego_vyw", "speed": "ego_speed"}),
                  on=["drive", "frame"], how="left")
    c, s = np.cos(df["ego_yaw"]), np.sin(df["ego_yaw"])
    dvx, dvy = df["vxw"] - df["ego_vxw"], df["vyw"] - df["ego_vyw"]
    df["vrel_x"] = c * dvx + s * dvy
    df["vrel_y"] = -s * dvx + c * dvy
    # object's own (world) velocity expressed along the ego axes: lateral component used for cut-in / crossing
    df["vobj_lat"] = -s * df["vxw"] + c * df["vyw"]
    df["rel_heading"] = wrap_angle(df["yaww"] - df["ego_yaw"])
    df["range"] = np.hypot(df["x"], df["y"])

    g = tax["class_groups"]
    df["group"] = np.where(df["cls"].isin(g["vehicle"]), "vehicle", np.where(df["cls"].isin(g["vru"]), "vru", "other"))

    oa = tax["object_attributes"]
    geo = tax["ego_geometry"]
    df["distance_bin"] = _bin(df["range"].to_numpy(), oa["distance_bin"]["edges"], oa["distance_bin"]["labels"])
    df["occlusion_level"] = df["occlusion"].astype(str).map(oa["occlusion_level"]).fillna("unknown")
    df["truncation_level"] = df["truncation"].astype(str).map(oa["truncation_level"]).fillna("unknown")

    tb = oa["ttc_bin"]
    curv = np.where(df["ego_speed"] > 1.0, df["yaw_rate"] / df["ego_speed"].clip(lower=1.0), 0.0)
    df["y_path"] = df["y"] - 0.5 * curv * df["x"] ** 2
    df["in_path"] = (df["x"] > 0) & (df["y_path"].abs() <= geo["corridor_half_width_m"])
    df["gap"] = df["x"] - df["l"] / 2 - geo["front_offset_m"]
    closing = -df["vrel_x"]
    ok = df["in_path"] & (closing >= tb["min_closing_speed_mps"]) & (df["gap"] > 0)
    df["ttc"] = np.where(ok, df["gap"] / closing.where(ok, 1.0), np.inf)
    lab = _bin(df["ttc"].to_numpy(), tb["edges_s"], tb["labels"])
    df["ttc_bin"] = np.where(ok, lab, np.where(df["in_path"], tb["not_closing"], None))
    return df


def _cut_in_events(obj: pd.DataFrame, cfg: dict, corridor: float) -> pd.DataFrame:
    """Rows (drive, frame, track_id) where a vehicle enters the corridor from the side."""
    ev = []
    veh = obj[obj["group"] == "vehicle"]
    for (drive, tid), tr in veh.groupby(["drive", "track_id"]):
        tr = tr.set_index("frame")
        frames = tr.index.to_numpy()
        # same corridor as ``in_path`` (arc from the yaw rate), so a car ahead in a curve is not a cut-in
        inside = tr["in_path"] & (tr["x"] <= cfg["max_range_m"])
        for f in frames:
            if not inside.get(f, False) or inside.get(f - 1, True):
                continue  # need the first frame inside, with the previous frame labelled and outside
            f0 = f - cfg["lookback_frames"]
            if f0 not in tr.index or abs(tr.at[f0, "y_path"]) < cfg["outside_lateral_m"]:
                continue
            row = tr.loc[f]
            toward = -np.sign(tr.at[f0, "y_path"]) * row["vobj_lat"]
            if toward < cfg["min_lateral_speed_mps"]:
                continue
            if abs(np.degrees(row["rel_heading"])) > cfg["max_rel_heading_deg"]:
                continue
            ev.append((drive, int(f), int(tid)))
    return pd.DataFrame(ev, columns=["drive", "frame", "track_id"])


def tag_frames(obj: pd.DataFrame, ego: pd.DataFrame, tax: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (frame_tags: one row per (drive, frame, tag), cut_in_events)."""
    ft = tax["frame_tags"]
    geo = tax["ego_geometry"]
    corridor = geo["corridor_half_width_m"]
    tags: list[tuple[str, int, str]] = []

    def add(mask_df: pd.DataFrame, tag: str):
        for d, f in mask_df[["drive", "frame"]].drop_duplicates().itertuples(index=False):
            tags.append((d, int(f), tag))

    em = ft["ego_motion"]
    add(ego[ego["speed"] < em["ego_stationary"]["speed_below_mps"]], "ego_stationary")
    add(ego[ego["speed"] >= em["ego_moving"]["speed_at_least_mps"]], "ego_moving")
    add(ego[ego["yaw_rate"] > em["ego_turning_left"]["yaw_rate_above_radps"]], "ego_turning_left")
    add(ego[ego["yaw_rate"] < em["ego_turning_right"]["yaw_rate_below_radps"]], "ego_turning_right")
    add(ego[ego["acc_fwd"] < em["ego_braking"]["forward_accel_below_mps2"]], "ego_braking")

    veh = obj[obj["group"] == "vehicle"]
    vru = obj[obj["group"] == "vru"]
    deg = np.degrees(obj["rel_heading"].abs())

    lv = ft["lead_vehicle"]["lead_vehicle_following"]
    lead = veh[veh["in_path"] & (veh["x"] <= lv["max_range_m"])
               & (np.degrees(veh["rel_heading"].abs()) <= lv["max_rel_heading_deg"])]
    add(lead[lead["ego_speed"] >= lv["min_ego_speed_mps"]], "lead_vehicle_following")
    add(lead[lead["ego_speed"] < ft["lead_vehicle"]["queued_behind_lead"]["max_ego_speed_mps"]], "queued_behind_lead")

    ci = ft["cut_in"]["cut_in"]
    events = _cut_in_events(obj, ci, corridor)
    span = []
    for d, f, _ in events.itertuples(index=False):
        span += [(d, f + k) for k in range(ci["tag_frames_after"] + 1)]
    nframes = ego.groupby("drive")["frame"].max().to_dict()
    add(pd.DataFrame([s for s in span if s[1] <= nframes[s[0]]], columns=["drive", "frame"]), "cut_in")

    vc = ft["vru"]
    add(vru, "vru_present")
    add(vru[vru["range"] <= vc["vru_near"]["max_range_m"]], "vru_near")
    p = vc["vru_in_path"]
    add(vru[(vru["x"] > 0) & (vru["x"] <= p["max_range_m"]) & (vru["y"].abs() <= p["max_lateral_m"])], "vru_in_path")
    c = vc["vru_crossing"]
    toward = -np.sign(vru["y"]) * vru["vobj_lat"]
    vru_cross = vru[(vru["x"] > 0) & (vru["x"] <= c["max_range_m"]) & (vru["y"].abs() <= c["max_lateral_m"])
                    & (toward >= c["min_lateral_speed_mps"])]
    add(vru_cross, "vru_crossing")

    rw = ft["right_of_way_proxies"]
    ct = rw["crossing_traffic"]
    dveh = deg.loc[veh.index]
    cross = veh[(veh["speed"] >= ct["min_speed_mps"]) & (dveh >= ct["rel_heading_deg"][0])
                & (dveh <= ct["rel_heading_deg"][1]) & (veh["x"] > 0) & (veh["x"] <= ct["max_range_m"])
                & (veh["y"].abs() <= ct["max_lateral_m"])]
    add(cross, "crossing_traffic")
    oc = rw["oncoming_traffic"]
    onc = veh[(veh["speed"] >= oc["min_speed_mps"]) & (dveh >= oc["min_rel_heading_deg"]) & (veh["x"] > 0)
              & (veh["x"] <= oc["max_range_m"])]
    add(onc, "oncoming_traffic")

    tdf = pd.DataFrame(tags, columns=["drive", "frame", "tag"]).drop_duplicates()
    has = {t: set(map(tuple, tdf[tdf["tag"] == t][["drive", "frame"]].to_numpy())) for t in tdf["tag"].unique()}

    def combo(name, a, b_list):
        keys = has.get(a, set()) & set().union(*[has.get(b, set()) for b in b_list])
        for d, f in sorted(keys):
            tags.append((d, int(f), name))

    combo("left_turn_across_oncoming", "ego_turning_left", ["oncoming_traffic"])
    combo("ego_yielding_candidate", "ego_stationary", ["crossing_traffic", "vru_crossing"])

    # TTC frame tag: bin of the minimum in-path TTC (only frames with something in the corridor ahead)
    tb = tax["object_attributes"]["ttc_bin"]
    inpath = obj[obj["in_path"]]
    if len(inpath):
        mn = inpath.groupby(["drive", "frame"])["ttc"].min().reset_index()
        lab = _bin(mn["ttc"].to_numpy(), tb["edges_s"], tb["labels"])
        mn["tag"] = np.where(np.isfinite(mn["ttc"]), lab, tb["not_closing"])
        for d, f, t in mn[["drive", "frame", "tag"]].itertuples(index=False):
            tags.append((d, int(f), t))

    td = ft["traffic_density"]
    near = veh[veh["range"] <= td["max_range_m"]].groupby(["drive", "frame"]).size()
    counts = ego.set_index(["drive", "frame"]).index.to_series().map(near).fillna(0).to_numpy()
    lab = _bin(counts, td["edges"], td["labels"])
    for (d, f), t in zip(ego[["drive", "frame"]].itertuples(index=False), lab):
        tags.append((d, int(f), t))

    out = pd.DataFrame(tags, columns=["drive", "frame", "tag"]).drop_duplicates().sort_values(["drive", "frame", "tag"])
    return out.reset_index(drop=True), events


def tag_events(frame_tags: pd.DataFrame) -> pd.DataFrame:
    """Contiguous runs of a tag within a drive (sequence-level view): drive, tag, start, end, n_frames."""
    rows = []
    for (d, t), g in frame_tags.groupby(["drive", "tag"]):
        f = np.sort(g["frame"].to_numpy())
        breaks = np.where(np.diff(f) > 1)[0]
        starts = np.r_[f[0], f[breaks + 1]]
        ends = np.r_[f[breaks], f[-1]]
        rows += [(d, t, int(s), int(e), int(e - s + 1)) for s, e in zip(starts, ends)]
    return pd.DataFrame(rows, columns=["drive", "tag", "start", "end", "n_frames"])
