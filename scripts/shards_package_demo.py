"""End-to-end run of the shard tooling on the real P12 sources; writes results/shards/*.json.

Phases (each can be run alone with --phase):
  pack      KITTI (7 drives) and LeRobot (767 episodes) -> schema v1, WebDataset + Parquet, local
  verify    verify the 4 local variants
  upload    upload to MinIO under s3://<bucket>/datasets/<dataset>/<version>/<format>, verify from S3,
            then delete the S3 copies (disk budget)
  faults    real-data fault demo on a small KITTI pack: each fault on a fresh copy, verifier exit code
  migrate   v1 -> v2 for all 4 variants (LeRobot WebDataset: crash after 3 shards, resume, rerun),
            verify, compatibility-reader check
  resume_eq clean (uninterrupted) migration of LeRobot WebDataset vs the resumed one: manifest bytes
  cleanup   delete local shards

Generated shards live in --work (default ~/work/rdqa-shards), never in the repo.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from rdqa.config import REPO_ROOT, get_settings, load_params
from rdqa.shards import faults
from rdqa.shards import manifest as mf
from rdqa.shards.blobio import S3Blobs
from rdqa.shards.migrate import SimulatedCrash, migrate
from rdqa.shards.packer import Packer, pack, variant_dir
from rdqa.shards.reader import V1Reader, iter_samples
from rdqa.shards.schema import field_names
from rdqa.shards.sources import kitti_drive_splits, kitti_samples, lerobot_samples
from rdqa.shards.upload import upload
from rdqa.shards.verify import verify

RES = REPO_ROOT / "results" / "shards"
MB = 1 << 20


def save(name: str, obj) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=1) + "\n")
    print(f"wrote results/shards/{name}")


def load(name: str):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else {}


def du(path: Path) -> int:
    if not path.exists():
        return 0
    return int(subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True).stdout.split()[0])


def minio_bytes() -> int | None:
    r = subprocess.run(["docker", "exec", "rdqa-shards-minio", "du", "-sb", "/data"], capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.returncode == 0 else None


def disk_log(work: Path, phase: str) -> None:
    log = load("disk_log.json") or {"entries": []}
    log["entries"].append({"phase": phase, "work_dir_bytes": du(work), "minio_data_bytes": minio_bytes()})
    save("disk_log.json", log)


def copy_manifest(var: Path, ds: str, ver: str, fmt: str) -> None:
    dst = RES / "manifests" / ds / ver / fmt
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(var / mf.MANIFEST_JSON, dst / mf.MANIFEST_JSON)


def variants(work: Path, ver: str):
    for ds in ("kitti", "lerobot"):
        for fmt in ("wds", "parquet"):
            yield ds, fmt, variant_dir(work / "datasets", ds, ver, fmt)


def phase_pack(a) -> None:
    s, params = get_settings(), load_params()
    out = {}
    p12_data = Path(a.p12_data).expanduser()
    for ds in ("kitti", "lerobot"):
        lineage: dict = {"tool": "rdqa.shards"}
        lineage.update(_git())
        if ds == "kitti":
            from rdqa.shards.__main__ import dvc_lineage

            autolabels = json.loads((p12_data / "autolabels" / "autolabels.json").read_text())
            lineage["dvc"] = dvc_lineage(p12_data, ["data/autolabels/autolabels.json"])
            lineage.update({"source_root": "$RDQA_KITTI_ROOT", "p12_minio": {
                "bucket": "rdqa-raw", "object_key": "kitti/<drive>/<index:010d>.png"}})
            samples = kitti_samples(s.kitti_root, kitti_drive_splits(params), lineage, params["kitti"]["ref"],
                                    autolabels, params["qc"]["image"])
        else:
            lineage.update({"source_root": "$RDQA_LEROBOT_ROOT", "p12_minio": {
                "bucket": "rdqa-raw", "object_key": "lerobot/<dataset>/episodes/episode_<ep:06d>.parquet"}})
            samples = lerobot_samples(s.lerobot_root, lineage)
        packers = [Packer(variant_dir(a.work / "datasets", ds, "v001", f), ds, "v001", 1, f, field_names(ds, 1),
                          int(a.target_mb * MB), 32 * MB) for f in ("wds", "parquet")]
        t0 = time.perf_counter()
        ms = pack(samples, packers, lineage)
        dt = time.perf_counter() - t0
        out[ds] = {"seconds_one_pass_both_formats": round(dt, 2), "target_shard_mb": a.target_mb, "variants": {}}
        for m in ms:
            var = variant_dir(a.work / "datasets", ds, "v001", m["format"])
            copy_manifest(var, ds, "v001", m["format"])
            sizes = [x["bytes"] for x in m["shards"]]
            out[ds]["variants"][m["format"]] = {
                "samples": m["num_samples"], "shards": m["num_shards"], "bytes": m["bytes"],
                "shard_mb_min": round(min(sizes) / MB, 2), "shard_mb_median": round(sorted(sizes)[len(sizes) // 2] / MB, 2),
                "shard_mb_max": round(max(sizes) / MB, 2), "content_digest": m["content_digest"],
                "splits": {k: {kk: v[kk] for kk in ("num_samples", "num_shards", "num_groups", "bytes")}
                           for k, v in m["splits"].items()}}
        out[ds]["lineage_summary"] = {k: v for k, v in ms[0]["lineage"].items() if k in ("dvc", "episodes",
                                      "episodes_per_split", "frames_without_image", "code_commit", "code_dirty")}
        if ds == "kitti":
            out[ds]["lineage_summary"]["frames_without_lidar"] = {
                d: v["frames_without_lidar"] for d, v in ms[0]["lineage"]["drives"].items()}
            out[ds]["lineage_summary"]["qc_failed_frames"] = {
                d: v["qc_failed"] for d, v in ms[0]["lineage"]["drives"].items()}
        print(ds, json.dumps(out[ds]["variants"])[:400])
    save("packaging.json", out)
    disk_log(a.work, "after pack v001")


def _git() -> dict:
    from rdqa.shards.__main__ import _git as g

    return g()


def phase_verify(a) -> None:
    out = {}
    for ds, fmt, var in variants(a.work, "v001"):
        r = verify(str(var))
        out[f"{ds}/{fmt}"] = {k: r[k] for k in ("exit_code", "shards_read", "bytes_read", "seconds", "failed_checks")}
        out[f"{ds}/{fmt}"]["MB_per_s"] = round(r["bytes_read"] / MB / r["seconds"], 1)
        print(ds, fmt, out[f"{ds}/{fmt}"])
    save("verify_local_v001.json", out)


def phase_upload(a) -> None:
    out, vr = {}, {}
    for ds, fmt, var in variants(a.work, "v001"):
        uri = f"s3://{a.bucket}/datasets/{ds}/v001/{fmt}"
        rec = upload(var, uri)
        out[f"{ds}/{fmt}"] = {"location": uri, "seconds": rec["seconds"], "bytes": rec["bytes"],
                              "MB_per_s": round(rec["bytes"] / MB / rec["seconds"], 1),
                              "bucket_versioning": rec["bucket_versioning"], "objects": len(rec["objects"]) + 1}
        (RES / "upload_receipts").mkdir(parents=True, exist_ok=True)
        (RES / "upload_receipts" / f"{ds}_v001_{fmt}.json").write_text(json.dumps(rec, indent=1) + "\n")
        r = verify(uri)
        vr[f"{ds}/{fmt}"] = {k: r[k] for k in ("exit_code", "shards_read", "bytes_read", "seconds", "failed_checks")}
        vr[f"{ds}/{fmt}"]["MB_per_s"] = round(r["bytes_read"] / MB / r["seconds"], 1)
        print(ds, fmt, out[f"{ds}/{fmt}"], vr[f"{ds}/{fmt}"])
    disk_log(a.work, "after upload v001 (local + MinIO copies)")
    for ds, fmt, _ in variants(a.work, "v001"):
        S3Blobs(f"s3://{a.bucket}/datasets/{ds}/v001/{fmt}").delete_prefix()
    disk_log(a.work, "after deleting the MinIO copies")
    save("upload_v001.json", out)
    save("verify_s3_v001.json", vr)


def phase_faults(a) -> None:
    s, params = get_settings(), load_params()
    base = a.work / "faultdemo"
    shutil.rmtree(base, ignore_errors=True)
    drives = kitti_drive_splits(params)
    packers = [Packer(variant_dir(base / "clean", "kitti", "v001", f), "kitti", "v001", 1, f, field_names("kitti", 1),
                      16 * MB, 8 * MB) for f in ("wds", "parquet")]
    pack(kitti_samples(s.kitti_root, drives, {}, params["kitti"]["ref"], None, params["qc"]["image"], 12), packers)
    rows = []
    for fmt in ("wds", "parquet"):
        clean = variant_dir(base / "clean", "kitti", "v001", fmt)
        m = mf.parse((clean / mf.MANIFEST_JSON).read_bytes())
        r0 = verify(str(clean))
        rows.append({"format": fmt, "fault": "none", "shard": None, "exit_code": r0["exit_code"],
                     "failed_checks": r0["failed_checks"], "seconds": r0["seconds"]})
        shard = next(x["path"] for x in m["shards"] if x["split"] == "train")
        for i, fault in enumerate(faults.FAULTS):
            for seed in range(3):
                work = base / f"{fmt}_{fault}_{seed}"
                shutil.copytree(clean, work)
                info = faults.inject(work, fault, shard, seed=seed + 10 * i, other_split="eval")
                r = verify(str(work))
                rows.append({"format": fmt, "fault": fault, "seed": seed, "shard": shard, "exit_code": r["exit_code"],
                             "failed_checks": r["failed_checks"], "seconds": r["seconds"],
                             "detail": (r["findings"][0]["detail"] if r["findings"] else None),
                             "inject": {k: v for k, v in info.items() if k != "offsets"}})
                shutil.rmtree(work)
        print(fmt, [(x["fault"], x["exit_code"]) for x in rows if x["format"] == fmt])
    m = mf.parse((variant_dir(base / "clean", "kitti", "v001", "wds") / mf.MANIFEST_JSON).read_bytes())
    save("fault_demo_kitti.json", {"data": f"KITTI, first 12 frames of each of the 7 drives ({m['num_samples']} samples, "
                                           f"{m['num_shards']} WebDataset shards, target 16 MB)", "rows": rows})
    shutil.rmtree(base)


def phase_migrate(a) -> None:
    out = {}
    for ds, fmt, var in variants(a.work, "v001"):
        dst = variant_dir(a.work / "datasets", ds, "v002", fmt)
        name = f"{ds}/{fmt}"
        if ds == "lerobot" and fmt == "wds":
            t0 = time.perf_counter()
            try:
                migrate(str(var), dst, 2, "v002", crash_after=3)
            except SimulatedCrash as e:
                crash = {"crashed": str(e), "seconds_before_crash": round(time.perf_counter() - t0, 2),
                         "checkpointed_shards": len(json.loads((dst / "_migration_checkpoint.json").read_text())["done"]),
                         "partial_tmp_files": [str(p.relative_to(dst)) for p in dst.rglob("*.tmp")]}
            r = migrate(str(var), dst, 2, "v002")
            r2 = migrate(str(var), dst, 2, "v002")
            out[name] = {"mode": "serial, crash after 3 shards then resume", "crash": crash, "resume": _short(r),
                         "rerun": _short(r2)}
        else:
            r = migrate(str(var), dst, 2, "v002", workers=a.migrate_workers)
            out[name] = {"mode": f"{a.migrate_workers} worker processes", "run": _short(r)}
        v = verify(str(dst))
        out[name]["verify_v002"] = {k: v[k] for k in ("exit_code", "shards_read", "seconds")}
        copy_manifest(dst, ds, "v002", fmt)
        print(name, json.dumps(out[name])[:300])
    # compatibility reader: v2 read as v1 must equal the v1 shards, sample for sample
    for ds in ("kitti", "lerobot"):
        t0 = time.perf_counter()
        v1 = iter_samples(variant_dir(a.work / "datasets", ds, "v001", "wds"))
        v2 = iter_samples(variant_dir(a.work / "datasets", ds, "v002", "wds"), as_version=1)
        n = same = 0
        reader = V1Reader()
        for x, y in zip(v1, v2, strict=True):
            n += 1
            same += x == y
            reader.parse(y)
        out[f"compat/{ds}"] = {"samples": n, "v2_as_v1_identical_to_v1": same, "v1_reader_parsed": n,
                               "seconds": round(time.perf_counter() - t0, 2)}
        print("compat", ds, out[f"compat/{ds}"])
    save("migration_v001_to_v002.json", out)
    disk_log(a.work, "after migrate to v002")


def _short(r: dict) -> dict:
    d = {k: v for k, v in r.items() if k != "shard_seconds"}
    if r["migrated_now"]:
        d["MB_per_s_out"] = round(r["bytes_out"] / MB / r["seconds"], 1)
        d["samples_per_s"] = round(r["samples"] / r["seconds"], 1)
    return d


def phase_resume_eq(a) -> None:
    for fmt in ("wds", "parquet"):  # free space first
        shutil.rmtree(variant_dir(a.work / "datasets", "kitti", "v002", fmt), ignore_errors=True)
    src = variant_dir(a.work / "datasets", "lerobot", "v001", "wds")
    clean = a.work / "datasets" / "lerobot_v002_clean_wds"
    shutil.rmtree(clean, ignore_errors=True)
    r = migrate(str(src), clean, 2, "v002")
    resumed = variant_dir(a.work / "datasets", "lerobot", "v002", "wds")
    same = (clean / mf.MANIFEST_JSON).read_bytes() == (resumed / mf.MANIFEST_JSON).read_bytes()
    res = load("migration_v001_to_v002.json")
    res["resume_equivalence/lerobot/wds"] = {"clean_serial_run": _short(r), "manifest_bytes_identical": same}
    save("migration_v001_to_v002.json", res)
    print("resume equivalence", same)
    shutil.rmtree(clean)


def phase_cleanup(a) -> None:
    disk_log(a.work, "before cleanup")
    shutil.rmtree(a.work / "datasets", ignore_errors=True)
    disk_log(a.work, "after deleting packaged datasets")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="+", default=["pack", "verify", "upload", "faults", "migrate", "resume_eq"])
    ap.add_argument("--work", type=Path, default=Path("~/work/rdqa-shards").expanduser())
    ap.add_argument("--p12-data", default="~/ws/robot-data-qa-pipeline/data")
    ap.add_argument("--bucket", default="rdqa-shards")
    ap.add_argument("--target-mb", type=float, default=128.0)
    ap.add_argument("--migrate-workers", type=int, default=4)
    a = ap.parse_args()
    for p in a.phase:
        t0 = time.perf_counter()
        globals()[f"phase_{p}"](a)
        print(f"phase {p}: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
