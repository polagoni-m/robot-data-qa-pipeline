"""AV label QA on KITTI raw tracklets: scenario tags, SQL label checks vs injected errors, balance reports.

    python scripts/av_label_qa.py [--out results/av_label_qa] [--db postgresql://...]

Needs the KITTI raw drives (``RDQA_KITTI_ROOT``), their OXTS packets (``RDQA_KITTI_OXTS_ROOT``) and a
PostgreSQL server (``RDQA_AVQA_DB_URL``). Writes only aggregates and label-row references (drive, track,
frame) to the output folder, never KITTI data itself.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rdqa.avqa import balance, checks, inject, labels3d, lidar_odometry, tagger  # noqa: E402
from rdqa.config import REPO_ROOT, load_params  # noqa: E402
from rdqa.ingest import select_kitti  # noqa: E402

INK, INK2, BAR = "#1f2328", "#59636e", "#2f6fb0"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9cfd6")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color="#eceff3", linewidth=0.8)
    ax.set_axisbelow(True)


def barh(series: pd.Series, title: str, xlabel: str, path: Path, log: bool = False):
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(s) + 1.2))
    ax.barh(s.index.astype(str), s.to_numpy(), color=BAR, height=0.7)
    if log:
        ax.set_xscale("log")
    for y, v in enumerate(s.to_numpy()):
        ax.text(v, y, f" {v:g}", va="center", fontsize=7, color=INK2)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    _style(ax, title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def heatmap(df: pd.DataFrame, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    im = ax.imshow(df.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(df.shape[1]), df.columns, fontsize=8, color=INK2)
    ax.set_yticks(range(df.shape[0]), df.index, fontsize=8, color=INK2)
    vmax = df.to_numpy().max()
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.iat[i, j]
            ax.text(j, i, f"{v:g}", ha="center", va="center", fontsize=7, color="white" if v > vmax * 0.55 else INK)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def recall_curves(tab: pd.DataFrame, path: Path):
    types = list(tab["error_type"].unique())
    fig, axes = plt.subplots(1, len(types), figsize=(3.2 * len(types), 2.8), sharey=True)
    for ax, et in zip(np.atleast_1d(axes), types):
        t = tab[tab["error_type"] == et]
        ax.plot(range(len(t)), t["recall_any"], marker="o", color=BAR, linewidth=2, markersize=6)
        ax.set_xticks(range(len(t)), t["magnitude_bin"], rotation=30, fontsize=7)
        ax.set_ylim(-0.05, 1.05)
        _style(ax, f"{et} ({t['unit'].iloc[0]})")
        ax.grid(axis="y", color="#eceff3")
    np.atleast_1d(axes)[0].set_ylabel("recall (any check)", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def gps_jump_report(kitti_root: Path, oxts_root: Path, drives: list[str]) -> list[dict]:
    rows = []
    for d in drives:
        ox, ts = labels3d.load_oxts(oxts_root / d[:10] / d)
        pm = labels3d.oxts_poses_mercator(ox)
        pi = labels3d.oxts_poses(ox, ts)
        v_gps = np.linalg.norm(np.diff(pm[:, :2, 3], axis=0), axis=1) / np.diff(ts)
        v_dr = np.linalg.norm(np.diff(pi[:, :2, 3], axis=0), axis=1) / np.diff(ts)
        vf = np.hypot(ox[:, 8], ox[:, 9])
        k = int(np.argmax(v_gps))
        rows.append({"drive": d, "frames": len(ts), "max_speed_from_gps_mps": round(float(v_gps.max()), 2),
                     "at_frame": k + 1, "max_oxts_speed_mps": round(float(vf.max()), 2),
                     "max_speed_dead_reckoning_mps": round(float(v_dr.max()), 2),
                     "frames_gps_speed_gt_1.5x_oxts": int((v_gps > 1.5 * np.maximum(vf[1:], 1.0)).sum())})
    return rows


def ego_velocity_check(kitti_root: Path, oxts_root: Path, drives: list[str], every: int,
                       max_median_diff: float) -> tuple[dict, dict]:
    """OXTS velocity vs LiDAR scan matching per drive; LiDAR velocity for the drives that disagree.

    Returns (report per drive, {drive: [N, 2] forward/left IMU velocity} for the replaced drives).
    """
    report, overrides = {}, {}
    for d in drives:
        ox, ts = labels3d.load_oxts(oxts_root / d[:10] / d)
        velo_dir = kitti_root / d[:10] / d / "velodyne_points" / "data"
        T_velo_imu = labels3d.read_imu_to_velo(kitti_root / d[:10] / "calib_imu_to_velo.txt")
        yaw = ox[:, labels3d.OXTS_FIELDS.index("yaw")]
        vfl = ox[:, [labels3d.OXTS_FIELDS.index("vf"), labels3d.OXTS_FIELDS.index("vl")]]
        sv = lidar_odometry.scan_velocities(velo_dir, ts, yaw, every=every, v_guess=vfl)
        r = lidar_odometry.oxts_vs_lidar(sv, vfl, T_velo_imu)
        r["every_nth_scan_pair"] = every
        r["velocity_source"] = "oxts"
        if r.get("median_abs_diff_mps") is not None and r["median_abs_diff_mps"] > max_median_diff:
            full = lidar_odometry.scan_velocities(velo_dir, ts, yaw, every=1, v_guess=vfl)
            overrides[d] = lidar_odometry.imu_velocity_from_scans(full, ts, T_velo_imu)
            r["velocity_source"] = "lidar_scan_matching"
            r["scan_pairs_used"] = int((full["inlier_frac"] >= 0.5).sum())
            r["scan_pairs_total"] = len(full)
        report[d] = r
    return report, overrides


MAG_BINS = {  # error type -> (edges, unit)
    "size_jump": ([0.0, 0.1, 0.2, 0.3, 0.5], "relative size change"),
    "teleport": ([0.0, 0.5, 1.0, 2.0, 4.0, 8.0], "offset m"),
    "heading_flip": ([90, 120, 150, 180], "heading error deg"),
    "duplicate": ([0.0, 0.25, 0.5, 0.75, 1.0], "offset m"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "av_label_qa"))
    ap.add_argument("--db", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    params = load_params()
    cfg = params["av_label_qa"]
    kitti_root = Path(os.environ.get("RDQA_KITTI_ROOT", "~/data/av/kitti_raw")).expanduser()
    oxts_root = Path(os.environ.get("RDQA_KITTI_OXTS_ROOT", "~/data/av/kitti_raw_e2")).expanduser()
    t_start = time.perf_counter()
    timings = {}

    # ---- 1. tracked 3D labels ------------------------------------------------------------------
    t0 = time.perf_counter()
    evc = cfg["ego_velocity_check"]
    vel_report, vel_overrides = ego_velocity_check(kitti_root, oxts_root, cfg["drives"], evc["every_nth_scan_pair"],
                                                   evc["max_median_abs_diff_mps"])
    vel_report = {"rule": f"LiDAR velocity replaces OXTS vf/vl when the median |OXTS - LiDAR| over the checked "
                          f"scan pairs is above {evc['max_median_abs_diff_mps']} m/s", "drives": vel_report}
    (out / "ego_velocity_check.json").write_text(json.dumps(vel_report, indent=1))
    timings["ego_velocity_check_s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    labels, ego = labels3d.load_drives(kitti_root, oxts_root, cfg["drives"], vel_overrides)
    timings["load_labels_s"] = round(time.perf_counter() - t0, 2)
    gps = gps_jump_report(kitti_root, oxts_root, cfg["drives"])
    (out / "oxts_gps_jumps.json").write_text(json.dumps(gps, indent=1))

    # ---- 2. scenario tags ----------------------------------------------------------------------
    t0 = time.perf_counter()
    tax = tagger.load_taxonomy(REPO_ROOT / cfg["taxonomy"])
    obj = tagger.object_kinematics(labels, ego, tax)
    ftags, cutins = tagger.tag_frames(obj, ego, tax)
    events = tagger.tag_events(ftags)
    timings["tagging_s"] = round(time.perf_counter() - t0, 2)
    n_frames = len(ego)
    tag_counts = ftags.groupby("tag").size()
    ev_counts = events.groupby("tag").size()
    per_drive = ftags.groupby(["tag", "drive"]).size().unstack(fill_value=0)
    tag_tab = pd.DataFrame({"frames": tag_counts, "share_of_frames": (tag_counts / n_frames).round(4),
                            "events": ev_counts, "drives_with_tag": (per_drive > 0).sum(axis=1)}).fillna(0)
    tag_tab[["frames", "events", "drives_with_tag"]] = tag_tab[["frames", "events", "drives_with_tag"]].astype(int)
    tag_tab = tag_tab.sort_values("frames", ascending=False)
    tag_tab.to_csv(out / "scenario_tag_distribution.csv", index_label="tag")
    cutins.to_csv(out / "cut_in_events.csv", index=False)
    per_drive.to_csv(out / "scenario_tags_per_drive.csv")
    ttc_obj = obj[obj["ttc_bin"].notna()]
    ttc_dist = ttc_obj.groupby("ttc_bin").size()
    finite = obj[np.isfinite(obj["ttc"])]
    tags_json = {
        "frames": n_frames, "label_rows": len(labels), "tracks": int(labels.groupby(["drive", "track_id"]).ngroups),
        "drives": cfg["drives"], "tag_frames": tag_counts.to_dict(), "tag_events": ev_counts.to_dict(),
        "frames_with_any_vru": int(tag_counts.get("vru_present", 0)),
        "cut_in_events": len(cutins),
        "ttc_object_rows_by_bin": ttc_dist.to_dict(),
        "min_ttc_s": round(float(finite["ttc"].min()), 2) if len(finite) else None,
        "ttc_note": "longitudinal TTC, objects ahead in the ego corridor (1.8 m either side of the predicted arc)",
    }
    (out / "scenario_tags.json").write_text(json.dumps(tags_json, indent=1, default=int))
    barh(tag_tab["share_of_frames"] * 100, f"Scenario tags: share of {n_frames} KITTI raw frames (%)",
         "% of frames", out / "plots" / "scenario_tags.png")

    # ---- 3. SQL label checks -------------------------------------------------------------------
    conn = checks.connect(a.db)
    checks.ensure_schema(conn)
    t0 = time.perf_counter()
    checks.load_labels(conn, labels, "clean")
    timings["load_clean_into_postgres_s"] = round(time.perf_counter() - t0, 2)
    pg_version = conn.execute("SHOW server_version").fetchone()[0]
    clean_flags, clean_ms = checks.run_checks(conn, "clean")
    clean_flags.to_csv(out / "clean_label_flags.csv", index=False)
    n_rows = len(labels)
    clean_summary = {c: int((clean_flags["check"] == c).sum()) for c in checks.ALL_CHECKS}

    per_seed, all_flags, all_gt = [], [], []
    for seed in cfg["seeds"]:
        cor, gt = inject.inject_errors(labels, cfg["errors_per_type"], seed)
        ls = f"corrupted_seed{seed}"
        checks.load_labels(conn, cor, ls)
        fl, ms = checks.run_checks(conn, ls)
        sc = checks.score(fl, gt)
        sc.insert(0, "seed", seed)
        per_seed.append(sc)
        fl["seed"], gt["seed"] = seed, seed
        all_flags.append(fl)
        all_gt.append(gt)
        timings[f"checks_ms_{ls}"] = ms
    per_seed = pd.concat(per_seed, ignore_index=True)
    per_seed.to_csv(out / "check_scores_per_seed.csv", index=False)
    flags_all = pd.concat(all_flags, ignore_index=True)
    gt_all = pd.concat(all_gt, ignore_index=True)
    gt_all.to_csv(out / "injected_errors.csv", index=False)

    pooled = per_seed.groupby(["check", "target_error"], sort=False)[["injected_rows", "flagged_rows", "tp", "fp"]].sum()
    pooled["precision"] = (pooled["tp"] / pooled["flagged_rows"]).round(3)
    pooled["recall"] = (pooled["tp"] / pooled["injected_rows"]).round(3)
    rng_p = per_seed.groupby("check")["precision"].agg(["min", "max"])
    rng_r = per_seed.groupby("check")["recall"].agg(["min", "max"])
    pooled["precision_range_over_seeds"] = [f"{rng_p.at[c, 'min']:.3f}-{rng_p.at[c, 'max']:.3f}" for c, _ in pooled.index]
    pooled["recall_range_over_seeds"] = [f"{rng_r.at[c, 'min']:.3f}-{rng_r.at[c, 'max']:.3f}" for c, _ in pooled.index]
    pooled["false_flags_on_clean"] = [clean_summary[c] for c, _ in pooled.index]
    pooled["clean_flags_per_1k_rows"] = [round(1000 * clean_summary[c] / n_rows, 3) for c, _ in pooled.index]
    pooled = pooled.reset_index()
    pooled.to_csv(out / "check_scores.csv", index=False)

    # coverage by error type (any check), pooled over seeds
    cov = []
    for seed in cfg["seeds"]:
        c = checks.coverage_by_error(flags_all[flags_all["seed"] == seed], gt_all[gt_all["seed"] == seed])
        c["seed"] = seed
        cov.append(c)
    cov = pd.concat(cov)
    cov_pooled = cov.groupby("error_type")[["injected_rows", "flagged_by_any_check"]].sum()
    cov_pooled["recall_any"] = (cov_pooled["flagged_by_any_check"] / cov_pooled["injected_rows"]).round(3)

    # recall by magnitude
    flag_keys = set(zip(flags_all["seed"], flags_all["drive"], flags_all["track_id"].astype(int),
                        flags_all["frame"].astype(int)))
    gt_all["flagged_any"] = [(s, d, t, f) in flag_keys for s, d, t, f in
                             zip(gt_all["seed"], gt_all["drive"], gt_all["track_id"], gt_all["frame"])]
    mag_rows = []
    for et, (edges, unit) in MAG_BINS.items():
        g = gt_all[gt_all["error_type"] == et]
        names = [f"{lo:g}-{hi:g}" for lo, hi in zip(edges[:-1], edges[1:])]
        b = pd.cut(g["magnitude"], edges, labels=names, include_lowest=True)
        for iv, gg in g.groupby(b, observed=False):
            if len(gg):
                mag_rows.append({"error_type": et, "unit": unit, "magnitude_bin": str(iv),
                                 "injected_rows": len(gg), "flagged_any": int(gg["flagged_any"].sum()),
                                 "recall_any": round(float(gg["flagged_any"].mean()), 3)})
    mag = pd.DataFrame(mag_rows)
    mag.to_csv(out / "recall_by_magnitude.csv", index=False)
    recall_curves(mag, out / "plots" / "recall_by_magnitude.png")

    # heading threshold sweep: recall on injected heading errors vs flags on clean labels
    sweep = []
    for deg in cfg["heading_sweep_deg"]:
        p = {"heading_thr_rad": float(np.radians(deg))}
        n_clean = len(checks.run_check(conn, "heading_flip", "clean", p))
        tp = n_inj = n_flag = 0
        for seed in cfg["seeds"]:
            f = checks.run_check(conn, "heading_flip", f"corrupted_seed{seed}", p)
            g = gt_all[(gt_all["seed"] == seed) & (gt_all["error_type"] == "heading_flip")]
            fk = set(zip(f["drive"], f["track_id"], f["frame"]))
            gk = set(zip(g["drive"], g["track_id"], g["frame"]))
            tp += len(fk & gk)
            n_inj += len(gk)
            n_flag += len(fk)
        sweep.append({"threshold_deg": deg, "recall": round(tp / n_inj, 3), "precision": round(tp / n_flag, 3)
                      if n_flag else None, "flags_on_clean": n_clean})
    pd.DataFrame(sweep).to_csv(out / "heading_threshold_sweep.csv", index=False)

    qa_json = {
        "postgres_server_version": pg_version, "label_rows_clean": n_rows,
        "errors_per_type_per_seed": cfg["errors_per_type"], "seeds": cfg["seeds"],
        "check_params": checks.DEFAULT_PARAMS, "class_limits": checks.DEFAULT_LIMITS,
        "clean_flags": clean_summary, "clean_check_ms": clean_ms,
        "scores_pooled": pooled.to_dict(orient="records"),
        "coverage_any_check": cov_pooled.reset_index().to_dict(orient="records"),
        "heading_threshold_sweep": sweep,
    }
    (out / "label_qa.json").write_text(json.dumps(qa_json, indent=1, default=str))

    # ---- 4. balance ----------------------------------------------------------------------------
    # P12 splits: the frames the pipeline actually ingested (every 2nd camera frame, strided)
    sel = select_kitti(params, kitti_root)
    split_of = pd.DataFrame([(f.drive, f.index, s) for f, s in sel], columns=["drive", "frame", "split"])
    obj_split = obj.merge(split_of, on=["drive", "frame"], how="inner")
    groups = {"all_frames": obj}
    groups.update({f"p12_{s}": g for s, g in obj_split.groupby("split")})
    cls_order = ["Car", "Van", "Truck", "Tram", "Pedestrian", "Cyclist", "Person (sitting)", "Misc"]
    bal: dict = {"class_rows": {}, "class_tracks": {}, "distance": {}, "occlusion": {}, "ttc": {}, "tags": {}}
    dist_labels = tax["object_attributes"]["distance_bin"]["labels"]
    occ_labels = list(tax["object_attributes"]["occlusion_level"].values())
    ttc_labels = tax["object_attributes"]["ttc_bin"]["labels"] + [tax["object_attributes"]["ttc_bin"]["not_closing"]]
    cls_tab = {}
    for name, g in groups.items():
        rc = g.groupby("cls").size()
        tc = g.groupby(["drive", "track_id"])["cls"].first().value_counts()
        cls_tab[name] = rc.reindex(cls_order, fill_value=0)
        bal["class_rows"][name] = {"counts": rc.reindex(cls_order, fill_value=0).to_dict(),
                                   "metrics": balance.imbalance_metrics(rc, cls_order)}
        bal["class_tracks"][name] = {"counts": tc.reindex(cls_order, fill_value=0).to_dict(),
                                     "metrics": balance.imbalance_metrics(tc, cls_order)}
        dc = g.groupby("distance_bin").size()
        bal["distance"][name] = {"counts": dc.reindex(dist_labels, fill_value=0).to_dict(),
                                 "metrics": balance.imbalance_metrics(dc, dist_labels)}
        oc = g.groupby("occlusion_level").size()
        bal["occlusion"][name] = {"counts": oc.reindex(occ_labels, fill_value=0).to_dict(),
                                  "metrics": balance.imbalance_metrics(oc, occ_labels)}
        tc2 = g[g["ttc_bin"].notna()].groupby("ttc_bin").size()
        bal["ttc"][name] = {"counts": tc2.reindex(ttc_labels, fill_value=0).to_dict(),
                            "metrics": balance.imbalance_metrics(tc2, ttc_labels)}
    # scenario tags on P12 split frames
    ft_split = ftags.merge(split_of, on=["drive", "frame"], how="inner")
    split_frames = split_of.groupby("split").size()
    tag_order = list(tag_tab.index)
    tag_split = ft_split.groupby(["tag", "split"]).size().unstack(fill_value=0).reindex(tag_order, fill_value=0)
    tag_share_split = (tag_split / split_frames).round(3)
    tag_share_split.insert(0, "all_frames", (tag_counts / n_frames).round(3).reindex(tag_order))
    tag_share_split.to_csv(out / "scenario_tags_by_split.csv")
    scen_tags = [t for t in tag_order if not t.startswith(("density_", "ttc", "not_closing", "ego_moving"))]
    bal["tags"] = {"all_frames": balance.imbalance_metrics(tag_counts.reindex(scen_tags, fill_value=0), scen_tags)}
    bal["js_divergence_train_pool_vs_eval"] = {
        "class_rows": balance.js_divergence(bal["class_rows"]["p12_train_pool"]["counts"], bal["class_rows"]["p12_eval"]["counts"]),
        "distance": balance.js_divergence(bal["distance"]["p12_train_pool"]["counts"], bal["distance"]["p12_eval"]["counts"]),
        "occlusion": balance.js_divergence(bal["occlusion"]["p12_train_pool"]["counts"], bal["occlusion"]["p12_eval"]["counts"]),
        "ttc": balance.js_divergence(bal["ttc"]["p12_train_pool"]["counts"], bal["ttc"]["p12_eval"]["counts"]),
        "scenario_tags": balance.js_divergence(tag_split.get("train_pool", pd.Series(dtype=float)),
                                               tag_split.get("eval", pd.Series(dtype=float))),
    }
    bal["p12_split_frames"] = split_frames.to_dict()
    (out / "balance.json").write_text(json.dumps(bal, indent=1, default=int))

    xt = pd.crosstab(obj["distance_bin"], obj["occlusion_level"]).reindex(index=dist_labels, columns=occ_labels, fill_value=0)
    xt.to_csv(out / "distance_x_occlusion.csv")
    heatmap(xt, "Label rows by distance and occlusion (all 7 drives)", out / "plots" / "distance_x_occlusion.png")
    barh(pd.DataFrame(cls_tab)["all_frames"], "Label rows per class (all 7 drives, log scale)", "label rows",
         out / "plots" / "class_rows.png", log=True)
    barh(ttc_dist.reindex(ttc_labels, fill_value=0), "In-path object rows by TTC bin", "label rows",
         out / "plots" / "ttc_bins.png")

    # ---- 5. markdown report --------------------------------------------------------------------
    L = ["# AV label QA on KITTI raw tracklets (generated by scripts/av_label_qa.py)", "",
         f"7 drives, {n_frames} frames at 10 Hz, {n_rows} tracked 3D label rows, {tags_json['tracks']} tracks. "
         f"PostgreSQL {pg_version}. Seeds {cfg['seeds']}, {cfg['errors_per_type']} injected errors per type per seed.", "",
         "## SQL label checks: injected errors, pooled over seeds (`check_scores.csv`)", "",
         balance.md_table(pooled[["check", "target_error", "injected_rows", "flagged_rows", "tp", "fp", "precision",
                                  "recall", "precision_range_over_seeds", "recall_range_over_seeds",
                                  "false_flags_on_clean", "clean_flags_per_1k_rows"]], index=False), "",
         "Unscored check on the clean labels: " + ", ".join(f"{c} {clean_summary[c]}" for c in checks.UNSCORED_CHECKS), "",
         "## Recall by error type, any check (`label_qa.json`)", "", balance.md_table(cov_pooled), "",
         "## Recall by injected magnitude, any check (`recall_by_magnitude.csv`)", "", balance.md_table(mag, index=False), "",
         "## Heading-flip threshold sweep (`heading_threshold_sweep.csv`)", "", balance.md_table(pd.DataFrame(sweep), index=False), "",
         "## Flags on the clean KITTI labels (`clean_label_flags.csv`)", "",
         balance.md_table(clean_flags.groupby("check").size().rename("rows").to_frame()), "",
         "## OXTS GPS position vs dead reckoning (`oxts_gps_jumps.json`)", "", balance.md_table(pd.DataFrame(gps), index=False), "",
         "## OXTS velocity vs LiDAR scan matching (`ego_velocity_check.json`)", "", vel_report["rule"] + ".", "",
         balance.md_table(pd.DataFrame(vel_report["drives"]).T), "",
         "## Scenario tags (`scenario_tag_distribution.csv`)", "", balance.md_table(tag_tab), "",
         "## Scenario tag share by P12 split (`scenario_tags_by_split.csv`)", "",
         "Split frame counts: " + ", ".join(f"{k} {v}" for k, v in split_frames.items()), "", balance.md_table(tag_share_split), "",
         "## Class balance, label rows (`balance.json`)", "", balance.md_table(pd.DataFrame(cls_tab)), "",
         balance.md_table(pd.DataFrame({k: v["metrics"] for k, v in bal["class_rows"].items()}).drop("empty_categories")), "",
         "## Distance x occlusion, label rows (`distance_x_occlusion.csv`)", "", balance.md_table(xt), "",
         "## TTC bins, in-path object rows", "",
         balance.md_table(pd.DataFrame({k: v["counts"] for k, v in bal["ttc"].items()})), "",
         "## Imbalance metrics, all frames", "",
         balance.md_table(pd.DataFrame({"class (rows)": bal["class_rows"]["all_frames"]["metrics"],
                                        "class (tracks)": bal["class_tracks"]["all_frames"]["metrics"],
                                        "distance": bal["distance"]["all_frames"]["metrics"],
                                        "occlusion": bal["occlusion"]["all_frames"]["metrics"],
                                        "ttc": bal["ttc"]["all_frames"]["metrics"],
                                        "scenario tags": bal["tags"]["all_frames"]}).drop("empty_categories")), "",
         "## Train pool vs eval (P12 splits): Jensen-Shannon divergence, base 2", "",
         balance.md_table(pd.Series(bal["js_divergence_train_pool_vs_eval"]).rename("JS").to_frame()), ""]
    timings["total_s"] = round(time.perf_counter() - t_start, 2)
    L += ["## Runtime", "", f"`{json.dumps({k: v for k, v in timings.items() if not k.startswith('checks_ms')})}`",
          f"Check times on the clean set (ms): `{json.dumps(clean_ms)}`", f"Host: {platform.platform()}", ""]
    (out / "REPORT.md").write_text("\n".join(L))
    (out / "runtime.json").write_text(json.dumps(timings, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
