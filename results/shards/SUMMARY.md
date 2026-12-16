# Sharded dataset packaging: results

All numbers below are copied from the files in this directory. Everything ran on one laptop
(Ryzen 5 8645HS, 6 cores / 12 threads, 15.6 GB RAM visible to WSL2, RTX 4050 Laptop 6 GB, Windows 11 +
WSL2 Ubuntu 24.04, `study_prep.json`). The laptop was shared: during the throughput study an Android
emulator from another job was running (about 1.6 cores, 2.3 GB), and the 1-minute load average ranged
from 2.5 to 28.5 per run (`load1` in `throughput_raw.jsonl`; 2.7 to 24.9 as the median per config). **Scale: about 5 GB per packed copy
(3.5 GB KITTI + 1.5 GB LeRobot as WebDataset), at most 19.2 GB (10^9 bytes) of generated shards on disk
at once. Not "petabyte
scale"; the point is the mechanics (manifests, integrity, migration, loader behaviour), measured
honestly at laptop scale.**

## 1. Packaging (`packaging.json`, `manifests/`)

Schema v1, target shard size 128 MB, one source pass writes both formats. Splits by group: KITTI by
drive (P12's split: train 4 drives, eval 2, newsite 1), LeRobot by episode hash
(`sha256('episode_%06d') % 100`: <10 test, <20 val).

| dataset | samples | format | shards | bytes | shard MB min / median / max | pack time (both formats, incl. QC) |
|---|---|---|---|---|---|---|
| KITTI raw, 7 drives (camera PNG, LiDAR, calib, 2D+3D labels, P12 auto-labels, QC) | 1,285 | WebDataset | 28 | 3,461,724,160 | 4.58 / 126.55 / 127.92 | 64.2 s |
| | | Parquet | 28 | 3,453,662,478 | 2.02 / 126.5 / 127.88 | |
| LeRobot, 767 episodes (2 cameras, state, action, task, QC) | 56,737 | WebDataset | 14 | 1,508,136,960 | 2.44 / 127.99 / 128.01 | 167.4 s |
| | | Parquet | 10 | 1,179,420,345 | 52.15 / 123.11 / 123.15 | |

- LeRobot episodes per split: train 622, val 73, test 72. KITTI samples: train 735, eval 355, newsite 195.
- The tar format costs 28% more bytes than Parquet for LeRobot (1.51 GB vs 1.18 GB): each ~22 KB frame
  has 6 tar members, each with a 512-byte header and padding, while Parquet ZSTD-compresses the JSON
  columns. For KITTI (~2.7 MB per sample) the difference is 0.2%.
- Real defects carried into the QC flags: 2 frames of drive 0009 have a camera image but no LiDAR scan
  (`lidar_present: false`), and 1 LeRobot wrist-camera frame does not decode (the known episode 196
  defect from P12; `wrist_decode: false`, field absent).
- Lineage in every manifest: per-drive SHA-256 digests of the source images, scans and tracklets, calib
  file hashes, P12 MinIO object keys per sample, the code commit, and DVC: the MD5 of the P12
  auto-label file read (`38241265...`) matches the one in `dvc.lock` (`match: true`).
- Determinism: packing the same input twice gives the same manifest bytes and shard SHA-256s
  (`tests/test_shards_pack.py::test_pack_is_deterministic`).

## 2. Upload and verification (`upload_v001.json`, `upload_receipts/`, `verify_local_v001.json`, `verify_s3_v001.json`)

MinIO (single node, Docker on the same WSL2 VM, bucket versioning on). Shards first, manifest last.

| variant | upload s (MB/s) | verify local s (MB/s) | verify from S3 s (MB/s) | exit codes |
|---|---|---|---|---|
| KITTI WebDataset | 6.80 (485.3) | 4.53 (728.3) | 6.49 (508.7) | 0 / 0 |
| KITTI Parquet | 6.10 (539.8) | 4.94 (667.4) | 8.29 (397.3) | 0 / 0 |
| LeRobot WebDataset | 2.65 (542.5) | 7.39 (194.7) | 7.95 (181.0) | 0 / 0 |
| LeRobot Parquet | 2.06 (546.5) | 1.50 (750.9) | 2.15 (523.9) | 0 / 0 |

Verifying LeRobot tars is slower because Python's `tarfile` walks ~340,000 members; for Parquet only the
`__key__` column is read. Every object's S3 version id and ETag is in `upload_receipts/`.

## 3. Fault injection on real shards (`fault_demo_kitti.json`)

KITTI, first 12 frames of each of the 7 drives (84 samples, 16 WebDataset shards, target 16 MB). Each
fault on a fresh copy, 3 seeds, both formats (36 faulted copies + 2 clean):

| fault | exit code (WebDataset and Parquet, all 3 seeds) | checks that fired |
|---|---|---|
| none | 0 | - |
| flip_bytes (4 bytes) | 16 | checksum |
| truncate (to 50%) | 88 | size, checksum, unreadable |
| drop | 4 | missing |
| duplicate_sample (writer bug; size, checksum and count consistent) | 32 | duplicate key |
| duplicate_shard (same shard listed twice) | 32 | duplicate key |
| leak_split (train shard also listed under eval) | 160 | duplicate key + split leakage |

The unit tests repeat this on synthetic data and also cover a damaged tar header (exit 80), an edited
or invalid manifest, including totals or split summaries that disagree with the shard list (exit 3), quick mode (size only) and an unlisted stray file (warning, exit 0).

## 4. Schema v1 -> v2 migration (`migration_v001_to_v002.json`, `manifests/*/v002/`)

v2 renames `labels.json` -> `annotations.json` and adds `qc_score` (backfilled from the camera image).

| variant | mode | migrated / reused shards | seconds | samples/s |
|---|---|---|---|---|
| KITTI WebDataset | 4 processes | 28 / 0 | 25.5 | 50.3 |
| KITTI Parquet | 4 processes | 28 / 0 | 23.8 | 54.0 |
| LeRobot Parquet | 4 processes | 10 / 0 | 21.9 | 2,594.5 |
| LeRobot WebDataset | serial; crash in the middle of the 4th shard | 3 checkpointed, 1 partial `.tmp` left | 17.9 until the crash | |
| | resume | 11 / 3 | 68.9 | 823.9 |
| | rerun after completion | 0 / 14 | 0.027 | |
| | clean uninterrupted run (separate directory) | 14 / 0 | 77.3 | 733.9 |

- The resumed migration's manifest is byte-identical to the clean run's (`manifest_bytes_identical: true`).
- All 4 v2 variants verify with exit 0.
- Compatibility reader: every v2 sample read as v1 is identical to the original v1 sample (1,285 / 1,285
  KITTI, 56,737 / 56,737 LeRobot), and the unchanged v1 parser reads all of them.

## 5. DataLoader throughput study (`throughput_raw.jsonl`, `throughput_summary.csv`, `plots/`)

Subsets: KITTI drives 0009 + 0023 (461 samples, 1.26 GB, ~2.7 MB per sample, batch 8) and LeRobot's
first 100 episodes (7,172 samples, 156 MB payload, ~22 KB per sample, batch 64). Each sample is fully
decoded in the workers (PNG -> uint8 array, `.npy` -> array, JSON parsed). Three layouts carry the same
payload bytes: WebDataset tar, Parquet, and one file / S3 object per field (the "per-file" baseline:
5 files per KITTI sample, 6 per LeRobot sample, 43,032 objects for the LeRobot subset). Shard size
targets: KITTI 16 / 128 / 512 MB, LeRobot 4 / 16 / 64 MB. Each config: one untimed warm-up pass, then 3
timed epochs (worker start-up included); the tables give the median, `throughput_summary.csv` also has
min, max and spread. The data fits in the page cache and MinIO runs on the same machine, so these are
**warm-cache, loopback-network** numbers: they measure format, request and decode overhead, not disk or
network bandwidth.

### Samples/s, medium shard size (`plots/layouts_kitti.png`, `plots/layouts_lerobot.png`)

| dataset, storage | layout | w=0 | w=1 | w=2 | w=4 | w=8 |
|---|---|---|---|---|---|---|
| KITTI, local | WebDataset | 84 | 75 | 130 | 185 | 233 |
| | Parquet | 88 | 81 | 141 | 227 | 262 |
| | per-file | 97 | 90 | 152 | 229 | 295 |
| KITTI, MinIO | WebDataset | 75 | 59 | 107 | 163 | 208 |
| | Parquet | 70 | 55 | 103 | 158 | 182 |
| | per-file | 38 | 40 | 76 | 126 | 170 |
| LeRobot, local | WebDataset | 1,231 | 981 | 1,415 | 2,235 | 4,008 |
| | Parquet | 1,961 | 1,660 | 2,975 | 4,872 | 6,258 |
| | per-file | 1,481 | 1,299 | 2,416 | 4,030 | 5,549 |
| LeRobot, MinIO | WebDataset | 1,299 | 1,187 | 1,828 | 2,843 | 4,369 |
| | Parquet | 1,887 | 1,643 | 2,991 | 4,522 | 6,224 |
| | per-file | 65 | 55 | 121 | 210 | 349 |

Findings:
1. **Small samples over S3 are where per-file layouts break.** LeRobot per-file from MinIO: 65 samples/s
   at w=0 and 349 at w=8, vs 1,299-4,369 (WebDataset) and 1,887-6,224 (Parquet): 12.5x to 29x slower,
   because each sample is 6 GET requests. Its time to first batch at w=8 is 1.71 s vs 0.24-0.30 s for
   shards. Locally the same per-file layout is competitive (5,549 at w=8).
2. **Large samples are decode-bound.** KITTI locally: the three layouts are within 27% of each other,
   and per-file is even the fastest at w=8 (295). Over MinIO the per-file layout runs at about half the
   speed at w=0 (38 vs 75 for WebDataset) and the gap narrows with more workers (170 vs 208 at w=8).
3. **Fewer units than workers caps throughput** (`plots/shard_size_*.png`). KITTI WebDataset with 512 MB
   shards has 3 shards, so at most 3 workers have work: 152 samples/s at w=4 and 149 at w=8 locally, vs
   307 for 16 MB shards (81 shards) at w=8. Parquet with 512 MB files still scales (272 at w=8) because
   its 155 row groups are the parallel units. Same for LeRobot WebDataset 64 MB shards (5 shards):
   2,317 at w=4 and 2,490 at w=8 locally.
4. **Parquet beats WebDataset for small samples** (LeRobot w=8: 6,258 vs 4,008 local, 6,224 vs 4,369
   MinIO): a row group is decoded column-wise in one call, while the tar reader parses 6 members per
   sample in Python. This is the repo's pure-Python tar reader; a C tar reader would narrow the gap.
5. **num_workers=1 is slower than 0** everywhere (e.g. KITTI local WebDataset 84 -> 75): one worker does
   the same work plus the inter-process transfer of decoded arrays.
6. Spread: most configs are within 10% between repeats; the largest spreads (up to 70%) are on S3 at
   low worker counts and coincide with load from the other job on the laptop. Treat single-digit-%
   differences as noise.

### Shuffle buffer (local, medium shards, 4 workers; `plots/shuffle_buffer.png`)

"Same-group pairs" = share of adjacent samples in a batch from the same drive/episode (1.0 = sequential;
a full random permutation gave 0.486 for the 2 KITTI drives and 0.009 for the 100 LeRobot episodes).

| dataset | layout | buffer | samples/s | same-group pairs |
|---|---|---|---|---|
| KITTI | WebDataset | 0 / 8 / 32 / 128 | 199 / 200 / 200 / 191 | 0.992 / 0.908 / 0.739 / 0.570 |
| KITTI | Parquet | 0 / 8 / 32 / 128 | 238 / 227 / 223 / 195 | 0.995 / 0.525 / 0.501 / 0.512 |
| KITTI | per-file | sequential / random | 246 / 260 | 1.000 / 0.486 |
| LeRobot | WebDataset | 0 / 100 / 1000 / 5000 | 2,778 / 2,902 / 3,010 / 2,829 | 0.985 / 0.282 / 0.050 / 0.038 |
| LeRobot | Parquet | 0 / 100 / 1000 / 5000 | 4,340 / 4,442 / 4,119 / 4,270 | 0.981 / 0.262 / 0.044 / 0.036 |
| LeRobot | per-file | sequential / random | 3,573 / 3,645 | 0.986 / 0.009 |

Shard-order shuffling is switched on together with the buffer. The buffer costs little throughput here
(it holds raw bytes; KITTI 128 x ~2.7 MB x 4 workers is about 1.4 GB of RAM) but only approaches random
order when it is several times the length of a correlated run: LeRobot episodes are ~72 frames, and a
1000-sample buffer still leaves 5% same-episode pairs vs 0.9% for a true permutation. Parquet mixes
faster at small buffers because its shuffled units are row groups of ~3 KITTI samples, not 128 MB shards.

### GPU step (`gpu_note.json`, `plots/gpu_step.png`)

KITTI WebDataset medium shards, local, 4 workers, batch 8, a 2-layer conv net on half-resolution images
(53.3 MB peak GPU memory; 176 MB was in use by other processes before the run):

| mode | samples/s (median, min-max) |
|---|---|
| iterate only (CPU) | 211.1 (210.1-211.8) |
| GPU step, pin_memory off, fp32 | 208.6 (207.7-212.3) |
| GPU step, pin_memory off, AMP | 205.1 (194.7-205.5) |
| GPU step, pin_memory on, fp32 | 193.1 (176.6-196.5) |
| GPU step, pin_memory on, AMP | 195.2 (192.3-199.6) |

The loader is the bottleneck (the GPU step is too small to matter), so neither pinned memory nor AMP
helps; pinning adds a thread and a copy per batch and was about 7% slower here. This says nothing about
a real model, where overlapping host-to-device copies with compute is what pinning buys.

## 6. Disk (`disk_log.json`)

Peak 19.2 GB of generated data on disk (v1 + v2 of both datasets in both formats). While v1 was also in
MinIO: 9.6 GB local + 9.6 GB MinIO. The MinIO copies were deleted after the S3 verification (MinIO
frees the space a few seconds after the delete; the log entry was taken immediately and still shows it).
The study subsets used about 10 GB (9.97 GB, per study_prep.json) locally plus their MinIO copies. All generated shards were deleted at the
end; only manifests, receipts and results are committed.

## Bug found by the study
The first S3 pass failed with "Parquet magic bytes not found": forked DataLoader workers inherited the
parent's boto3 client and shared its pooled HTTP connections, so ranged reads from different workers
got each other's bytes. The client is now created per process (test `test_s3_client_is_per_process`);
all S3 rows recorded before the fix were discarded and rerun.

## Limitations
- Laptop scale (GBs, one node, one MinIO process on the same VM, loopback network). Real object stores
  add 10-100 ms per request; that would make the per-file penalty larger, not smaller.
- Warm page cache; no cold-disk numbers (dropping caches needs root, not used).
- A shared laptop under WSL2 with another job running; 3 repeats per config.
- The WebDataset reader is this repo's pure-Python reader (the `webdataset` library reads the same tars
  in a test, but was not benchmarked).
- `qc_score` is a simple sharpness + exposure heuristic, not a learned quality score.
- The fault demo injects one fault into one shard per copy; it shows each check works, not a detection rate.
