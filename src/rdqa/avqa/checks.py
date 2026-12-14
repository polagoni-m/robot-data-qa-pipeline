"""PostgreSQL label-QA checks (window functions over tracks) and their scoring against injected errors."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import psycopg

from .labels3d import LABEL_COLUMNS

SQL_DIR = Path(__file__).resolve().parent / "sql"
# check name -> error type it is meant to catch
CHECKS = {
    "class_flicker": "class_flip",
    "size_jump": "size_jump",
    "track_gap": "track_gap",
    "id_switch": "id_switch",
    "teleport_speed": "teleport",
    "position_spike": "teleport",
    "heading_flip": "heading_flip",
    "duplicate_track": "duplicate",
}
# checks with no injected counterpart: reported on the clean labels only
UNSCORED_CHECKS = ["class_speed_implausible"]
ALL_CHECKS = list(CHECKS) + UNSCORED_CHECKS
DEFAULT_PARAMS = {"switch_max_gap": 3, "switch_dist_m": 2.0, "heading_thr_rad": 1.5708, "dup_min_m": 0.4,
                  "dup_frac": 0.5}
DEFAULT_LIMITS = {  # cls: (vmax m/s, spike m, size tolerance)
    "Car": (40.0, 1.0, 0.10), "Van": (40.0, 1.0, 0.10), "Truck": (35.0, 1.0, 0.10), "Tram": (25.0, 1.0, 0.10),
    "Misc": (40.0, 1.0, 0.10), "Cyclist": (15.0, 0.6, 0.15), "Pedestrian": (7.0, 0.5, 0.15),
    "Person (sitting)": (3.0, 0.5, 0.15),
}


def db_url() -> str:
    return os.environ.get("RDQA_AVQA_DB_URL", "postgresql://rdqa:rdqa@localhost:15434/rdqa_avqa")


def connect(url: str | None = None) -> psycopg.Connection:
    return psycopg.connect(url or db_url(), autocommit=True)


def read_sql(name: str) -> str:
    return (SQL_DIR / f"{name}.sql").read_text()


def ensure_schema(conn: psycopg.Connection, limits: dict | None = None) -> None:
    conn.execute(read_sql("schema"))
    lim = limits or DEFAULT_LIMITS
    with conn.cursor() as cur:
        for cls, (vmax, spike, tol) in lim.items():
            cur.execute(
                "INSERT INTO qa_class_limits (cls, vmax_mps, spike_m, size_tol) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (cls) DO UPDATE SET vmax_mps = EXCLUDED.vmax_mps, spike_m = EXCLUDED.spike_m, "
                "size_tol = EXCLUDED.size_tol",
                (cls, float(vmax), float(spike), float(tol)),
            )


def load_labels(conn: psycopg.Connection, df: pd.DataFrame, label_set: str) -> int:
    """Replaces the rows of ``label_set`` with ``df`` (COPY)."""
    conn.execute("DELETE FROM av_labels WHERE label_set = %s", (label_set,))
    cols = ["label_set"] + LABEL_COLUMNS
    with conn.cursor() as cur:
        with cur.copy(f"COPY av_labels ({', '.join(cols)}) FROM STDIN") as cp:
            for rec in df[LABEL_COLUMNS].itertuples(index=False):
                cp.write_row((label_set, *[v.item() if hasattr(v, "item") else v for v in rec]))
    conn.execute("ANALYZE av_labels")
    return len(df)


def run_check(conn: psycopg.Connection, name: str, label_set: str, params: dict | None = None) -> pd.DataFrame:
    p = {**DEFAULT_PARAMS, **(params or {}), "label_set": label_set}
    with conn.cursor() as cur:
        cur.execute(read_sql(name), p)
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=["drive", "track_id", "frame", "detail"])


def run_checks(conn: psycopg.Connection, label_set: str, params: dict | None = None,
               checks: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    out, timing = [], {}
    for name in checks or ALL_CHECKS:
        t0 = time.perf_counter()
        f = run_check(conn, name, label_set, params)
        timing[name] = round((time.perf_counter() - t0) * 1000, 1)
        f.insert(0, "check", name)
        out.append(f)
    return pd.concat(out, ignore_index=True), timing


def _keys(df: pd.DataFrame) -> set[tuple]:
    return set(zip(df["drive"], df["track_id"].astype(int), df["frame"].astype(int)))


def score(flags: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Per-check precision / recall against the injected rows of its target error type."""
    rows = []
    for check, etype in CHECKS.items():
        f = _keys(flags[flags["check"] == check])
        g = _keys(gt[gt["error_type"] == etype])
        tp = len(f & g)
        other = len(f & (_keys(gt) - g))  # flags that hit a different injected error
        rows.append({
            "check": check, "target_error": etype, "injected_rows": len(g), "flagged_rows": len(f), "tp": tp,
            "fp": len(f) - tp, "fp_on_other_injected_errors": other,
            "precision": round(tp / len(f), 3) if f else None,
            "recall": round(tp / len(g), 3) if g else None,
        })
    return pd.DataFrame(rows)


def coverage_by_error(flags: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """For each injected error type: share of its rows flagged by any check, and by which checks."""
    rows = []
    for etype, g in gt.groupby("error_type"):
        gk = _keys(g)
        anyk = _keys(flags) & gk
        by = {c: len(_keys(flags[flags["check"] == c]) & gk) for c in CHECKS}
        rows.append({"error_type": etype, "injected_rows": len(gk), "flagged_by_any_check": len(anyk),
                     "recall_any": round(len(anyk) / len(gk), 3),
                     "by_check": {k: v for k, v in by.items() if v}})
    return pd.DataFrame(rows)
