"""Stage 1: ingest KITTI frames and LeRobot episodes into object storage + catalog, with QC."""

from __future__ import annotations

import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import delete, select

from . import kitti
from .catalog import Asset, QCResult, init_db, session_factory
from .config import Settings, load_params
from .faults import EPISODE_FAULTS, IMAGE_FAULTS, inject_episode, inject_image
from .qc import Check, EpisodeQCConfig, ImageQCConfig, check_episode, check_image, decode_video_frames
from .storage import get_store, sha256
from .utils import log, write_json


# --------------------------------------------------------------------------- selection
def select_kitti(params: dict, root: Path) -> list[tuple[kitti.KittiFrame, str]]:
    kp = params["kitti"]
    cap = kp.get("max_frames")
    out: list[tuple[kitti.KittiFrame, str]] = []

    def take(drives, stride, split, exclude_stride=None):
        sel = []
        for d in drives:
            fr = kitti.list_frames(root, d)
            if exclude_stride:  # frames of the same drives that are not in the train pool
                fr = [f for i, f in enumerate(fr) if i % exclude_stride != 0]
            sel += [(f, split) for f in fr[::stride]]
        if cap:
            step = max(1, len(sel) // cap)
            sel = sel[::step][:cap]
        out.extend(sel)

    take(kp["train_drives"], kp["train_stride"], "train_pool")
    take(kp["train_drives"], kp["heldout_stride"], "heldout", exclude_stride=kp["train_stride"])
    take(kp["eval_drives"], kp["eval_stride"], "eval")
    take(kp["newsite_drives"], kp["newsite_stride"], "newsite")
    return out


def _save_qc(s, asset: Asset, checks: list[Check]) -> None:
    s.execute(delete(QCResult).where(QCResult.asset_id == asset.id))
    for c in checks:
        s.add(QCResult(asset_id=asset.id, check=c.name, passed=bool(c.passed),
                       value=None if c.value is None else float(c.value), detail=c.detail[:500]))
    asset.qc_passed = all(c.passed for c in checks)


def _upsert(s, **kw) -> Asset:
    a = s.scalars(select(Asset).where(Asset.uid == kw["uid"], Asset.variant == kw.get("variant", "clean"))).first()
    if a is None:
        a = Asset(**kw)
        s.add(a)
    else:
        for k, v in kw.items():
            setattr(a, k, v)
    s.flush()
    return a


# --------------------------------------------------------------------------- KITTI
def ingest_kitti(settings: Settings, params: dict) -> dict:
    store = get_store(settings)
    Session = session_factory(settings.db_url)
    qcfg = ImageQCConfig(**params["qc"]["image"])
    frames = select_kitti(params, settings.kitti_root)
    kp = params["kitti"]["ref"]
    ref: dict[str, dict] = {}
    calibs: dict[str, kitti.Calib] = {}
    tracks: dict[str, list[kitti.Tracklet]] = {}
    stats = Counter()
    failed = Counter()
    seen: dict[str, str] = {}
    with Session() as s:
        for f, split in frames:
            data = f.path.read_bytes()
            digest = sha256(data)
            checks, rgb = check_image(data, qcfg, seen, f.frame_id, digest)
            key = f"kitti/{f.drive}/{f.index:010d}.png"
            if not store.exists(key):
                store.put(key, data, "image/png")
            a = _upsert(s, kind="kitti_frame", source="kitti_raw", uid=f.frame_id, variant="clean", split=split,
                        group=f.drive, uri=store.uri(key), sha256=digest,
                        width=None if rgb is None else rgb.shape[1], height=None if rgb is None else rgb.shape[0],
                        meta={"timestamp": f.timestamp, "key": key})
            _save_qc(s, a, checks)
            stats[split] += 1
            for c in checks:
                if not c.passed:
                    failed[c.name] += 1
            # reference boxes (KITTI 3D tracklets projected to the image)
            if f.drive not in tracks:
                ddir = kitti.drive_dir(settings.kitti_root, f.drive)
                tracks[f.drive] = kitti.parse_tracklets(ddir / "tracklet_labels.xml")
                calibs[f.drive] = kitti.Calib.from_date_dir(settings.kitti_root / f.drive[:10])
            boxes = kitti.reference_boxes(tracks[f.drive], calibs[f.drive], f.index, kp["min_height_px"],
                                          kp["max_occlusion"], kp["max_truncation"])
            ref[f.frame_id] = {"split": split, "boxes": [b.to_dict() for b in boxes]}
        s.commit()
    ref_path = settings.data_dir / "reference" / "kitti_ref_boxes.json"
    write_json(ref_path, ref)
    store.put("reference/kitti_ref_boxes.json", ref_path.read_bytes(), "application/json")
    n_eval = Counter()
    for v in ref.values():
        for b in v["boxes"]:
            if not b["ignore"]:
                n_eval[(v["split"], b["cls"])] += 1
    summary = {
        "frames_per_split": dict(stats),
        "qc_failures_on_source_frames": dict(failed),
        "reference_boxes_evaluated": {f"{k[0]}/{k[1]}": v for k, v in sorted(n_eval.items())},
        "reference_file": str(ref_path),
    }
    log.info("kitti ingest: %s", summary)
    return summary


# --------------------------------------------------------------------------- LeRobot
def load_lerobot(root: Path):
    info = json.loads((root / "meta" / "info.json").read_text())
    data = pd.concat([pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet"))], ignore_index=True)
    eps = pd.concat([pd.read_parquet(p) for p in sorted((root / "meta" / "episodes").rglob("*.parquet"))],
                    ignore_index=True)
    extra = {}
    jl = root / "meta" / "vlam_episodes.jsonl"
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                extra[int(r["episode_index"])] = r
    return info, data, eps, extra


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def ingest_lerobot(settings: Settings, params: dict) -> dict:
    root = settings.lerobot_root
    store = get_store(settings)
    Session = session_factory(settings.db_url)
    info, data, eps, extra = load_lerobot(root)
    fps = float(info["fps"])
    cfg = EpisodeQCConfig(fps=fps)
    max_ep = params["lerobot"].get("max_episodes")
    ep_ids = sorted(eps["episode_index"].tolist())[: max_ep or None]

    # whole-file video decode check, mapped back to episodes by timestamp range
    video_failures: dict[str, list[int]] = {}
    video_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    for vk in video_keys:
        for vp in sorted((root / "videos" / vk).rglob("*.mp4")):
            n_ok, missing = decode_video_frames(str(vp))
            rel = str(vp.relative_to(root))
            video_failures[rel] = missing
            key = f"lerobot/{root.name}/{rel}"
            if not store.exists(key):
                store.put(key, vp.read_bytes(), "video/mp4")
            log.info("video %s: %d decoded, failed %s", rel, n_ok, missing[:10])
    for mf in ("info.json", "stats.json", "tasks.parquet", "vlam_episodes.jsonl"):
        p = root / "meta" / mf
        if p.exists():
            store.put(f"lerobot/{root.name}/meta/{mf}", p.read_bytes())

    failed = Counter()
    flagged: dict[str, list[str]] = defaultdict(list)
    by_ep = {int(k): g.sort_values("index") for k, g in data.groupby("episode_index")}
    eps = eps.set_index("episode_index")
    with Session() as s:
        for ep in ep_ids:
            df = by_ep[ep]
            row = eps.loc[ep]
            checks = check_episode(df, cfg, expected_length=int(row["length"]))
            # video frames for this episode
            bad = []
            for vk in video_keys:
                chunk = int(row[f"videos/{vk}/chunk_index"])
                fidx = int(row[f"videos/{vk}/file_index"])
                rel = f"videos/{vk}/chunk-{chunk:03d}/file-{fidx:03d}.mp4"
                start = int(round(float(row[f"videos/{vk}/from_timestamp"]) * fps))
                stop = int(round(float(row[f"videos/{vk}/to_timestamp"]) * fps))
                bad += [f"{vk}:{i}" for i in video_failures.get(rel, []) if start <= i < stop]
            checks.append(Check("video_decode", not bad, len(bad), ";".join(bad)[:500]))
            uid = f"{root.name}/episode_{ep:06d}"
            key = f"lerobot/{root.name}/episodes/episode_{ep:06d}.parquet"
            blob = _parquet_bytes(df)
            store.put(key, blob, "application/vnd.apache.parquet")
            ex = extra.get(ep, {})
            a = _upsert(s, kind="episode", source="lerobot", uid=uid, variant="clean", split="episodes",
                        group=ex.get("skill"), uri=store.uri(key), sha256=sha256(blob), n_frames=len(df),
                        meta={"fps": fps, "instruction": ex.get("instruction"), "seed": ex.get("seed"), "key": key})
            _save_qc(s, a, checks)
            for c in checks:
                if not c.passed:
                    failed[c.name] += 1
                    flagged[c.name].append(f"episode {ep}: {c.detail[:120]}")
        s.commit()
    summary = {
        "dataset": root.name,
        "episodes": len(ep_ids),
        "frames": int(sum(len(by_ep[e]) for e in ep_ids)),
        "fps": fps,
        "video_decode_failures": {k: v for k, v in video_failures.items() if v},
        "qc_failures_on_source_episodes": dict(failed),
        "flagged": dict(flagged),
    }
    log.info("lerobot ingest: %s", {k: summary[k] for k in ("episodes", "frames", "qc_failures_on_source_episodes")})
    return summary


# --------------------------------------------------------------------------- fault injection
def fault_experiment(settings: Settings, params: dict) -> dict:
    """Copy clean items, inject known faults into some copies, run the same checks, compare."""
    rng = np.random.default_rng(params["seed"])
    store = get_store(settings)
    Session = session_factory(settings.db_url)
    rows = []

    # ---- episodes
    _, data, eps, _ = load_lerobot(settings.lerobot_root)
    cfg = EpisodeQCConfig()
    lengths = eps.set_index("episode_index")["length"].to_dict()
    with Session() as s:
        clean_ok = [a for a in s.scalars(select(Asset).where(Asset.kind == "episode", Asset.variant == "clean",
                                                            Asset.qc_passed.is_(True)))]
    n_copies = min(params["lerobot"]["fault_copies"], len(clean_ok))
    picks = rng.choice(len(clean_ok), size=n_copies, replace=False)
    copies = [clean_ok[i] for i in picks]
    plan = []
    i = 0
    for fault in EPISODE_FAULTS:
        for _ in range(params["lerobot"]["faults_per_type"]):
            plan.append(fault)
            i += 1
    plan += [None] * (n_copies - len(plan))
    by_ep = {int(k): g.sort_values("index") for k, g in data.groupby("episode_index")}
    with Session() as s:
        for a, fault in zip(copies, plan):
            ep = int(a.uid.rsplit("_", 1)[1])
            df = by_ep[ep]
            df2 = inject_episode(df, fault, rng) if fault else df
            checks = check_episode(df2, cfg, expected_length=int(lengths[ep]))
            key = f"faulty/{a.uid}.parquet"
            blob = _parquet_bytes(df2)
            store.put(key, blob)
            b = _upsert(s, kind="episode", source="lerobot", uid=a.uid, variant="faulty", split="fault_test",
                        group=a.group, uri=store.uri(key), sha256=sha256(blob), n_frames=len(df2),
                        meta={"injected": fault})
            _save_qc(s, b, checks)
            failed = sorted(c.name for c in checks if not c.passed)
            rows.append({"kind": "episode", "uid": a.uid, "injected": fault or "none",
                         "expected_check": EPISODE_FAULTS.get(fault, ""), "failed_checks": failed})
        s.commit()

    # ---- frames
    qcfg = ImageQCConfig(**params["qc"]["image"])
    with Session() as s:
        clean_fr = [a for a in s.scalars(select(Asset).where(Asset.kind == "kitti_frame", Asset.variant == "clean",
                                                            Asset.qc_passed.is_(True)).order_by(Asset.uid))]
    n_copies = min(params["qc"]["frame_fault_copies"], len(clean_fr))
    picks = rng.choice(len(clean_fr), size=n_copies, replace=False)
    copies = [clean_fr[i] for i in picks]
    faulted = [f for f in IMAGE_FAULTS for _ in range(params["qc"]["faults_per_type"])]
    # clean copies first, so a duplicated frame repeats bytes that the checker has already seen
    plan = [None] * (n_copies - len(faulted)) + faulted
    seen: dict[str, str] = {}
    with Session() as s:
        blobs = [store.get(a.meta["key"]) for a in copies]
        for j, (a, fault) in enumerate(zip(copies, plan)):
            data = blobs[j]
            if fault == "duplicate_frame":
                data = inject_image(data, fault, rng, other=blobs[0])
            elif fault:
                data = inject_image(data, fault, rng)
            digest = sha256(data)
            checks, _ = check_image(data, qcfg, seen, a.uid, digest)
            key = f"faulty/{a.uid}.png"
            store.put(key, data, "image/png")
            b = _upsert(s, kind="kitti_frame", source="kitti_raw", uid=a.uid, variant="faulty", split="fault_test",
                        group=a.group, uri=store.uri(key), sha256=digest, meta={"injected": fault})
            _save_qc(s, b, checks)
            failed = sorted(c.name for c in checks if not c.passed)
            rows.append({"kind": "frame", "uid": a.uid, "injected": fault or "none",
                         "expected_check": IMAGE_FAULTS.get(fault, ""), "failed_checks": failed})
        s.commit()

    table = []
    for kind, faults in (("episode", EPISODE_FAULTS), ("frame", IMAGE_FAULTS)):
        for fault, chk in faults.items():
            rs = [r for r in rows if r["kind"] == kind and r["injected"] == fault]
            table.append({"kind": kind, "fault": fault, "check": chk, "injected": len(rs),
                          "detected_by_expected_check": sum(chk in r["failed_checks"] for r in rs),
                          "detected_by_any_check": sum(bool(r["failed_checks"]) for r in rs)})
        clean = [r for r in rows if r["kind"] == kind and r["injected"] == "none"]
        table.append({"kind": kind, "fault": "none (clean copy)", "check": "any", "injected": len(clean),
                      "detected_by_expected_check": None,
                      "detected_by_any_check": sum(bool(r["failed_checks"]) for r in clean)})
    return {"table": table, "rows": rows}


def run(settings: Settings, params: dict, fresh: bool = False) -> dict:
    init_db(settings.db_url, drop=fresh)
    out = {"kitti": ingest_kitti(settings, params), "lerobot": ingest_lerobot(settings, params)}
    out["faults"] = fault_experiment(settings, params)
    res = settings.results_dir / "qc"
    write_json(res / "ingest_summary.json", {k: out[k] for k in ("kitti", "lerobot")})
    write_json(res / "fault_injection.json", out["faults"])
    pd.DataFrame(out["faults"]["table"]).to_csv(res / "fault_injection_table.csv", index=False)
    return out


if __name__ == "__main__":
    import argparse

    from .config import get_settings
    from .utils import setup_logging

    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    run(get_settings(), load_params(), fresh=args.fresh)
