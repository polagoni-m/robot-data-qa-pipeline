"""SQL label checks against a real PostgreSQL (RDQA_AVQA_DB_URL; skipped if no server is reachable)."""

import uuid

import numpy as np
import pandas as pd
import pytest

from avqa_synth import synthetic_labels, track_rows
from rdqa.avqa import checks
from rdqa.avqa.inject import inject_errors
from rdqa.avqa.labels3d import LABEL_COLUMNS

psycopg = pytest.importorskip("psycopg")


@pytest.fixture(scope="module")
def conn():
    try:
        c = checks.connect()
    except psycopg.OperationalError as e:
        pytest.skip(f"no PostgreSQL for the label-QA tests: {e}")
    checks.ensure_schema(c)
    yield c
    c.execute("DELETE FROM av_labels WHERE label_set LIKE 'pytest_%'")
    c.close()


def load(conn, df):
    ls = f"pytest_{uuid.uuid4().hex[:8]}"
    checks.load_labels(conn, df, ls)
    return ls


def flagged(conn, name, ls, **params):
    f = checks.run_check(conn, name, ls, params or None)
    return set(zip(f["drive"], f["track_id"], f["frame"]))


def test_clean_synthetic_labels_raise_no_flags(conn):
    ls = load(conn, synthetic_labels())
    fl, _ = checks.run_checks(conn, ls)
    assert fl.empty, fl.head().to_string()


def test_each_check_finds_a_handmade_error(conn):
    rows = []
    for tid in range(8):
        rows += track_rows("d", tid, "Car", 0.0, 10.0 * tid, 10.0, 0.0, 20)
    df = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    key = df.set_index(["track_id", "frame"]).index

    def at(tid, f):
        return int(np.flatnonzero(key == (tid, f))[0])

    df.at[at(0, 10), "cls"] = "Van"                      # class flicker
    df.loc[[at(1, 10), at(1, 11)], "l"] *= 1.3            # size jump on 2 frames
    df = df.drop(index=[at(2, 10), at(2, 11)])            # gap of 2 frames
    df.loc[(df.track_id == 3) & (df.frame >= 12), "track_id"] = 30   # ID switch -> track 30 starts at 12
    df.loc[at(4, 10), ["xw", "x"]] += 6.0                 # teleport 6 m (60 m/s implied)
    df.loc[at(5, 10), ["yw", "y"]] += 1.5                 # 1.5 m spike: below the speed limit, above spike_m
    df.loc[at(6, 10), ["yaww", "yaw"]] += np.pi           # heading flip
    dup = df[(df.track_id == 7) & (df.frame.between(5, 9))].copy()
    dup["track_id"], dup["xw"] = 70, dup["xw"] + 0.2      # duplicate of 5 frames
    df = pd.concat([df, dup], ignore_index=True)

    ls = load(conn, df)
    assert flagged(conn, "class_flicker", ls) == {("d", 0, 10)}
    assert flagged(conn, "size_jump", ls) == {("d", 1, 10), ("d", 1, 11)}
    assert flagged(conn, "track_gap", ls) == {("d", 2, 12)}
    assert flagged(conn, "id_switch", ls) == {("d", 30, 12)}
    assert flagged(conn, "teleport_speed", ls) == {("d", 4, 10)}
    assert flagged(conn, "position_spike", ls) == {("d", 4, 10), ("d", 5, 10)}
    assert flagged(conn, "heading_flip", ls) == {("d", 6, 10)}
    assert flagged(conn, "duplicate_track", ls) == {("d", 70, f) for f in range(5, 10)}
    assert flagged(conn, "class_speed_implausible", ls) == set()


def test_class_speed_implausible_flags_a_fast_pedestrian(conn):
    rows = track_rows("d", 0, "Pedestrian", 0, 0, 12.0, 0.0, 15, dims=(1.7, 0.6, 0.8))
    rows += track_rows("d", 1, "Pedestrian", 0, 20, 1.5, 0.0, 15, dims=(1.7, 0.6, 0.8))
    ls = load(conn, pd.DataFrame(rows, columns=LABEL_COLUMNS))
    assert flagged(conn, "class_speed_implausible", ls) == {("d", 0, 0)}
    assert flagged(conn, "teleport_speed", ls) == set()  # fast all along is not a teleport


def test_injected_discrete_errors_are_found_exactly(conn):
    clean = synthetic_labels(n_tracks=80, n_frames=25)
    cor, gt = inject_errors(clean, n_per_type=6, seed=11)
    ls = load(conn, cor)
    fl, _ = checks.run_checks(conn, ls)
    sc = checks.score(fl, gt).set_index("check")
    for c in ("class_flicker", "track_gap", "id_switch"):
        assert sc.at[c, "precision"] == 1.0 and sc.at[c, "recall"] == 1.0, sc.loc[c]
    # magnitude-dependent checks: no false flags on smooth synthetic tracks
    for c in ("size_jump", "position_spike", "heading_flip", "duplicate_track", "teleport_speed"):
        assert sc.at[c, "fp"] == 0, sc.loc[c]


def test_score_counts():
    flags = pd.DataFrame({"check": ["track_gap", "track_gap"], "drive": ["d", "d"], "track_id": [1, 2],
                          "frame": [5, 5], "detail": ["", ""]})
    gt = pd.DataFrame({"error_type": ["track_gap", "track_gap"], "drive": ["d", "d"], "track_id": [1, 3],
                       "frame": [5, 9], "detail": ["", ""], "magnitude": [1.0, 1.0]})
    r = checks.score(flags, gt).set_index("check").loc["track_gap"]
    assert (r["tp"], r["fp"], r["precision"], r["recall"]) == (1, 1, 0.5, 0.5)
