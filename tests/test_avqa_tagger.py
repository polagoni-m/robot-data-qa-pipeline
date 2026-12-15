import math

import numpy as np
import pandas as pd
import pytest

from avqa_synth import track_rows
from rdqa.avqa import balance, tagger
from rdqa.avqa.labels3d import LABEL_COLUMNS, oxts_poses, wrap_angle

TAX = tagger.load_taxonomy()


def moving_ego(drive, n, speed, dt=0.1, yaw_rate=0.0):
    f = np.arange(n)
    return pd.DataFrame({"drive": drive, "frame": f, "t": f * dt, "xw": speed * f * dt, "yw": 0.0, "yaww": 0.0,
                         "vxw": speed, "vyw": 0.0, "speed": speed, "yaw_rate": yaw_rate, "acc_fwd": 0.0})


def ego_relative(rows, ego):
    """Turns world-frame synthetic rows into ego-frame x/y for an ego driving along +x."""
    df = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    ex = ego.set_index("frame")["xw"]
    df["x"] = df["xw"] - df["frame"].map(ex)
    return df


def test_ttc_of_a_slower_lead_vehicle_matches_closed_form():
    ego = moving_ego("d", 40, speed=10.0)
    # lead car 30 m ahead in the ego lane, driving 5 m/s: closing speed 5 m/s
    lab = ego_relative(track_rows("d", 0, "Car", 30.0, 0.0, 5.0, 0.0, 40), ego)
    obj = tagger.object_kinematics(lab, ego, TAX)
    r = obj[obj["frame"] == 10].iloc[0]
    gap = (30.0 + 5.0 * 1.0 - 10.0 * 1.0) - 4.2 / 2 - TAX["ego_geometry"]["front_offset_m"]
    assert r["vrel_x"] == pytest.approx(-5.0, abs=1e-6)
    assert r["ttc"] == pytest.approx(gap / 5.0, rel=1e-6)
    assert r["ttc_bin"] == "ttc3-5s"
    ft, _ = tagger.tag_frames(obj, ego, TAX)
    tags = set(ft[ft["frame"] == 10]["tag"])
    assert {"lead_vehicle_following", "ttc3-5s", "ego_moving"} <= tags


def test_same_speed_lead_is_not_closing_and_object_beside_path_has_no_ttc():
    ego = moving_ego("d", 20, speed=10.0)
    rows = track_rows("d", 0, "Car", 20.0, 0.0, 10.0, 0.0, 20) + track_rows("d", 1, "Car", 15.0, 6.0, 0.0, 0.0, 20)
    obj = tagger.object_kinematics(ego_relative(rows, ego), ego, TAX)
    lead = obj[obj["track_id"] == 0]
    side = obj[obj["track_id"] == 1]
    assert (lead["ttc_bin"] == "not_closing").all()
    assert side["ttc_bin"].isna().all() and np.isinf(side["ttc"]).all()


def test_curved_corridor_follows_the_ego_turn():
    # ego turning left: curvature 0.02 1/m; a car 20 m ahead and 4 m to the left lies on the predicted arc
    ego = moving_ego("d", 5, speed=10.0, yaw_rate=0.2)
    lab = pd.DataFrame(track_rows("d", 0, "Car", 20.0, 4.0, 0.0, 0.0, 5), columns=LABEL_COLUMNS)
    obj = tagger.object_kinematics(lab, ego, TAX)
    assert obj["in_path"].all()


def test_cut_in_detected_for_lateral_entry_but_not_for_a_car_staying_in_its_lane():
    ego = moving_ego("d", 40, speed=10.0)
    rows = []
    # cutter: starts 3.5 m to the left, moves right at 1 m/s while driving 10 m/s
    for k in range(40):
        y = 3.5 - 1.0 * k * 0.1
        xw = 15.0 + 10 * k * 0.1
        rows.append(("d", 0, k, k * 0.1, "Car", 1.5, 1.8, 4.2, 15.0, y, -1, 0.0, xw, y, -1, 0.0, 0.0, 0, 0))
    rows += track_rows("d", 1, "Car", 15.0, -3.5, 10.0, 0.0, 40)  # stays in the right lane
    lab = ego_relative(rows, ego)
    obj = tagger.object_kinematics(lab, ego, TAX)
    ft, ev = tagger.tag_frames(obj, ego, TAX)
    assert list(ev["track_id"]) == [0]
    f_entry = int(ev["frame"].iloc[0])
    assert f_entry == min(k for k in range(40) if abs(3.5 - 1.0 * k * 0.1) <= 1.8)  # first frame inside
    assert set(ft[ft["tag"] == "cut_in"]["frame"]) == set(range(f_entry, f_entry + 11))


def test_car_ahead_on_the_curved_path_is_not_a_cut_in():
    # ego turning left (curvature 0.02 1/m); a car ahead stays on the predicted arc y = 0.01 x^2 while the
    # gap closes, so its straight-line |y| drops from 4 m to below 1.8 m. It never leaves the corridor.
    ego = moving_ego("d", 40, speed=10.0, yaw_rate=0.2)
    rows = []
    for k in range(40):
        x = 20.0 - 0.3 * k
        y = 0.01 * x ** 2
        rows.append(("d", 0, k, k * 0.1, "Car", 1.5, 1.8, 4.2, x, y, -1, 0.0, x, y, -1, 0.0, 0.0, 0, 0))
    obj = tagger.object_kinematics(pd.DataFrame(rows, columns=LABEL_COLUMNS), ego, TAX)
    assert obj["in_path"].all()
    assert (obj["y"].abs() > 1.8).any() and (obj["y"].abs() <= 1.8).any()
    _, ev = tagger.tag_frames(obj, ego, TAX)
    assert ev.empty


def test_vru_tags_and_object_attributes():
    ego = moving_ego("d", 10, speed=0.0)
    rows = track_rows("d", 0, "Pedestrian", 8.0, 3.0, 0.0, -1.0, 10, dims=(1.7, 0.6, 0.8))  # walking toward path
    lab = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    lab.loc[:, "occlusion"] = 1
    obj = tagger.object_kinematics(lab, ego, TAX)
    assert set(obj["distance_bin"]) == {"0-10m"}
    assert set(obj["occlusion_level"]) == {"partly_occluded"}
    ft, _ = tagger.tag_frames(obj, ego, TAX)
    tags = set(ft[ft["frame"] == 5]["tag"])
    assert {"vru_present", "vru_near", "vru_in_path", "vru_crossing", "ego_stationary",
            "ego_yielding_candidate"} <= tags


def test_tag_events_split_runs():
    ft = pd.DataFrame({"drive": "d", "frame": [1, 2, 3, 7, 8], "tag": "x"})
    ev = tagger.tag_events(ft)
    assert ev[["start", "end", "n_frames"]].values.tolist() == [[1, 3, 3], [7, 8, 2]]


def test_dead_reckoning_pose_integrates_forward_velocity():
    n = 11
    ox = np.zeros((n, 30))
    ox[:, 5] = math.pi / 2  # heading north
    ox[:, 8] = 10.0  # vf
    T = oxts_poses(ox, np.arange(n) * 0.1)
    assert T[-1, :3, 3] == pytest.approx([10.0, 0.0, 0.0], abs=1e-9)  # world = first pose frame: forward is +x


def test_wrap_angle():
    assert wrap_angle(3 * math.pi / 2) == pytest.approx(-math.pi / 2)


def test_imbalance_metrics_and_js():
    m = balance.imbalance_metrics({"a": 90, "b": 10, "c": 0})
    assert m["imbalance_ratio"] == 9.0 and m["empty_categories"] == ["c"]
    assert m["majority_share"] == 0.9
    u = balance.imbalance_metrics({"a": 5, "b": 5})
    assert u["normalized_entropy"] == 1.0 and u["effective_categories"] == 2.0
    assert balance.js_divergence({"a": 1}, {"a": 3}) == 0.0
    assert balance.js_divergence({"a": 1}, {"b": 1}) == 1.0
