# robot-data-qa-pipeline

A local, end-to-end data pipeline for robot and driving data. It ingests LeRobot-format robot
episodes and KITTI camera frames into MinIO (S3 API) with a PostgreSQL catalog and quality checks,
auto-labels frames with **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`) plus **SlimSAM**
(`nielsr/slimsam-50-uniform`, SAM ViT-B pruned to 50%), scores the auto-labels against a reference
subset, mines hard frames into a review queue with a small web review app, versions the train/eval
splits with DVC, fine-tunes YOLOv8n with MLflow tracking, gates promotion on mAP@0.5 and ONNX parity,
and monitors input drift with PSI/KS. A Prefect flow runs all stages; the stack runs in Docker Compose.

Everything here ran on one laptop: Ryzen 5 8645HS, RTX 4050 Laptop GPU (6 GB), Windows 11 + WSL2
(Ubuntu 24.04). All numbers below are copied from files in [`results/`](results/) (collected in
[`results/SUMMARY.md`](results/SUMMARY.md) by `scripts/make_summary.py`). The robot episodes are
MuJoCo simulation recordings; the driving frames are a few hundred KITTI raw frames.

## Architecture

```mermaid
flowchart LR
  subgraph Sources [read-only sources]
    K[KITTI raw drives<br/>image_02 + 3D tracklets]
    L[LeRobot v3 dataset<br/>767 MuJoCo episodes]
  end
  subgraph Stack [Docker Compose: rdqa-*]
    M[(MinIO<br/>S3 buckets)]
    P[(PostgreSQL<br/>catalog, MLflow, Prefect)]
    MF[MLflow server<br/>tracking + registry]
    PF[Prefect server]
    RV[Review app<br/>FastAPI + HTML/JS]
  end
  K --> I[ingest + QC<br/>decode/size/blur/exposure/dup<br/>frame gaps, timestamps, action range, video decode]
  L --> I
  I --> M & P
  I --> A[auto-label<br/>Grounding DINO tiny + SlimSAM]
  A --> Q[label quality vs audit subset<br/>hard-sample mining -> review queue]
  Q --> RV
  RV -->|accept / fix / delete / add| P
  Q --> D[split + YOLO dataset<br/>lineage manifest]
  D -->|dvc push| M
  D --> T[fine-tune YOLOv8n<br/>baseline: COCO zero-shot]
  T --> MF
  T --> G{gate: mAP@0.5 margin<br/>+ ONNX parity}
  G -->|promote: alias champion| MF
  G --> O[ONNX export<br/>ONNX Runtime check]
  T --> DR[drift monitor<br/>PSI + KS on image stats,<br/>embeddings, detector confidence]
  PF -. orchestrates .- I & A & Q & D & T & G & DR
```

| Stage | Code | Output |
|---|---|---|
| Ingest + QC (+ fault injection) | `src/rdqa/ingest.py`, `qc.py`, `faults.py`, `kitti.py` | MinIO `rdqa-raw`, Postgres `assets`, `qc_results`; `results/qc/` |
| Auto-label | `autolabel.py` (Grounding DINO tiny, SlimSAM) | Postgres `labels`; `data/autolabels/` |
| Label quality, mining, review | `labelquality.py`, `mining.py`, `review/` | `review_queue`, `label_corrections`; `results/autolabel/` |
| Split + version | `dataset.py`, `dvc.yaml` | `data/datasets/*` (DVC, remote `s3://rdqa-dvc`) |
| Train + track | `train.py`, `evaluate.py`, `metrics.py` | MLflow experiment `rdqa-detector`; `results/train/` |
| Gate + export | `gate.py` | MLflow registry `rdqa-kitti-yolov8n`; ONNX; `results/gate/` |
| Drift | `drift.py` | `results/drift/` |
| Orchestration | `flows/pipeline.py` (Prefect), `stages.py`, `cli.py` | `results/pipeline/`, Postgres `stage_runs` |

### Data used
- **KITTI raw** (7 drives of 2011_09_26, camera 2): `train_pool` 246 frames from 4 drives (auto-labelled,
  used for training), `heldout` 99 other frames of the same drives (drift false-alarm check), `eval` 119
  frames from 2 different drives (detector evaluation only), `newsite` 65 frames from a 7th drive
  (drift). Drive-level split: no drive is in more than one of train/eval/newsite.
- **Reference boxes** ("hand-checked subset" stand-in): KITTI's own 3D tracklet annotations projected
  into the image (`kitti.py`). Nothing was checked by a person. Small (< 25 px), heavily occluded or
  truncated objects and look-alike classes (van, truck, tram, sitting person) are ignore regions.
- **LeRobot episodes**: the 767 simulated Franka episodes (56,737 frames, 10 Hz) recorded by the
  `vla-manipulation` project, read from its dataset folder without modification.

## Results

### Quality checks: injected vs detected (`results/qc/fault_injection_table.csv`)
Known faults were injected into copies of clean items; the same checks then ran unchanged.

| item | fault | check | injected | detected by that check |
|---|---|---|---|---|
| episode | 3 dropped frames | dropped_frames | 3 | 3 |
| episode | +0.5 s timestamp jump | timestamp_gaps | 3 | 3 |
| episode | swapped timestamps | timestamp_monotonic | 3 | 3 |
| episode | action z = 1.5 m | action_range | 3 | 3 |
| episode | NaN in state | finite_values | 3 | 3 |
| episode | none (clean copy) | any check | 25 | 0 flagged |
| frame | truncated PNG | decode | 3 | 3 |
| frame | half resolution | size | 3 | 3 |
| frame | Gaussian blur r=4 | blur | 3 | 3 |
| frame | 4% brightness | exposure | 3 | 3 |
| frame | duplicated bytes | duplicate | 3 | 3 |
| frame | none (clean copy) | any check | 25 | 0 flagged |

On the untouched source data the checks flagged one item: episode 196, whose wrist-camera video frame
14199 does not decode (`results/qc/ingest_summary.json`). This matches the defect already listed in
the source dataset's card. The injected faults are simple and the sample is small (3 per type), so this
shows the checks work, not a detection rate on real-world faults.

### Auto-label quality: Grounding DINO tiny (`IDEA-Research/grounding-dino-tiny`) + SlimSAM (`nielsr/slimsam-50-uniform`, SAM ViT-B 50% pruned) vs KITTI reference (`results/autolabel/label_quality.json`)
Audit subset: 74 of the 246 auto-labelled frames (30%, seeded), IoU ≥ 0.5, boxes ≥ 25 px tall.

| score threshold | precision | recall | F1 |
|---|---|---|---|
| 0.25 | 0.484 | 0.942 | 0.639 |
| 0.35 | 0.662 | 0.933 | 0.775 |
| 0.45 | 0.851 | 0.848 | 0.849 |
| 0.50 | 0.946 | 0.704 | 0.807 |
| 0.60 | 0.966 | 0.251 | 0.399 |

| class | reference boxes in audit | AP@0.5 | P / R / F1 at 0.35 |
|---|---|---|---|
| car | 211 | 0.933 | 0.716 / 0.967 / 0.823 |
| pedestrian | 3 | 0.611 | 0.107 / 1.000 / 0.194 |
| cyclist | 9 | 0.167 | 1.000 / 0.111 / 0.200 |

Cars are labelled well; pedestrians get many false positives and cyclists are mostly missed. The
pedestrian and cyclist rows rest on 3 and 9 reference boxes, so they are very uncertain. Per-class keep
thresholds were then chosen by best F1 on the audit subset: car 0.45, pedestrian 0.50, cyclist 0.40.
Auto-labelling speed: 0.53 s per frame (Grounding DINO tiny + SlimSAM, RTX 4050), 246 frames in 129 s
(`results/pipeline/flow_full_stage_summaries.log`).

### Hard-sample mining and review (`results/autolabel/mining.json`, `review_simulation.json`)
Priority = uncertain-score boxes + boxes whose SAM mask fills < 35% of the box + disagreements with
a COCO YOLOv8n. The top 20% of frames (49 of 246) go to the review queue.

| | value |
|---|---|
| label errors per queued frame (FP + missed, vs reference) | 2.45 |
| ... per non-queued frame | 1.41 |
| ... per frame for a random queue of the same size | 1.61 |
| share of all label errors that sit in the queue (20% of frames) | 30.2% |
| Spearman correlation priority vs errors | 0.50 |

The queue was then worked through the review service by a **scripted reviewer that reads the KITTI
reference boxes** (a simulation, not a person): 372 accepts, 434 deletes, 1 fix, 9 adds. Queued frames
went from P/R/F1 0.533 / 0.896 / 0.669 to 1.000 / 0.993 / 0.996; the whole pool from F1 0.771 to 0.831.

**Hours saved (ESTIMATE, not measured):** 4.4 h for this 246-frame pool, from
`manual = frames × 5 s + boxes × 10 s` vs
`assisted = queued frames × 5 s + (accepts + deletes) × 2 s + fixes × 5 s + adds × 10 s`.
The per-action times are assumptions written in `params.yaml` (`review_estimate`); no one was timed.
The box count behind the manual figure (1,662) is the pool's labels after review, which still include
auto-label false positives outside the queue, and the assisted pool is not error-free (F1 0.831). Counting
only the 725 non-ignored reference boxes gives 1.8 h; counting all 1,780 reference boxes (ignore regions
included) gives 4.7 h (`results/autolabel/hours_estimate_sensitivity.json`,
`scripts/hours_estimate_sensitivity.py`).

The review web app (`uvicorn rdqa.review.app:app`, port 18080 in Compose) lists the queue, draws the
boxes on the frame and lets a reviewer accept, fix (edit coordinates), delete, or add a box by
dragging; corrections are written to Postgres (`labels`, `label_corrections`, `review_queue`). It is
tested with FastAPI's TestClient (`tests/test_review_api.py`).

### Detector and promotion gate (`results/train/train_summary.json`, `results/gate/gate.json`)
YOLOv8n, 40 epochs at 960 px on the RTX 4050, evaluated on the 119 frames of the 2 eval drives
(291 car, 16 pedestrian, 10 cyclist reference boxes) with the project's own AP@0.5 evaluator.

| model | mAP@0.5 | car | pedestrian | cyclist |
|---|---|---|---|---|
| baseline: YOLOv8n COCO, zero-shot class mapping | 0.556 | 0.888 | 0.180 | 0.600 |
| candidate: fine-tuned on auto-labels from Grounding DINO tiny + SlimSAM-50 | 0.338 | 0.911 | 0.104 | 0.000 |
| fine-tuned on auto-labels + simulated review of the queue | 0.462 | 0.923 | 0.163 | 0.300 |

**Gate decision: REJECTED.** Rule: candidate mAP@0.5 must beat the baseline by ≥ 0.02 and the ONNX
export must match PyTorch. The auto-label fine-tune improves car AP (0.888 → 0.911) but loses
cyclists entirely, because the auto-labeller produced almost no cyclist labels; the mean over classes
drops by 0.218. This is the gate doing its job: a model that is better on the frequent class but
broken on a rare one is not promoted. The registry entry (`rdqa-kitti-yolov8n` version 3) got the
alias `rejected-latest`, not `champion` (versions 1 and 2 are the same candidate from the first flow run and a standalone gate
rerun after the parity-rule change). The reviewed-label run is shown for comparison only (its corrections come from the
reference boxes of the training drives, not from a person) and is not gated.

**ONNX parity** (`results/gate/onnx_parity.json`, 10 eval frames, CPU): max |PyTorch − ONNX Runtime| on
the raw head output = 1.4e-3 on box coordinates of up to 960 px (max relative difference 1.4e-4),
passing an `np.allclose`-style rule (atol 1e-3, rtol 1e-3). End metric: mAP@0.5 0.3383 (PyTorch CPU)
vs 0.3385 (ONNX Runtime CPU). The first rule tried, an absolute-only 1e-3 tolerance, failed on this
1.4e-3 px difference; that run is kept in `results/ablation/onnx_parity_abs_only_rule.json`.

An earlier training run with a single global keep threshold of 0.35 (instead of per-class thresholds)
scored 0.372 (auto) and 0.349 (reviewed) (`results/ablation/train_summary_global_keep035.json`).

### Drift monitor (`results/drift/drift_report.json`, `drift_table.csv`)
Features per frame: brightness, contrast, saturation, log Laplacian variance, 4 PCA components of an
ImageNet ResNet-18 embedding, and the candidate detector's mean top-5 confidence. Reference = the 246
train-pool frames. Each condition: 200 random windows of 50 frames, drawn from
the same 99 held-out (or 65 new-drive) frames, so windows overlap and the rates are not from 200
independent samples. Alert if any feature's PSI
(5 quantile bins) > 0.25, or (second rule) any KS p-value < 0.01 / 9.

| monitored data | PSI alert rate | KS alert rate |
|---|---|---|
| held-out frames, same drives, no shift (**false-alarm rate**) | 0.045 | 0.000 |
| new drive (never used elsewhere) | 1.00 | 1.00 |
| darken 4% (severity 1) | 0.93 | 0.50 |
| darken 8–20% (severity 2–5) | 1.00 | 1.00 |
| fog blend 4% (severity 1) | 1.00 | 1.00 |
| Gaussian blur σ 0.4 px (severity 1) | 1.00 | 0.15 |
| fog / blur, severity 2–5 | 1.00 | 1.00 |

PSI catches even the mildest shifts but false-alarms on 4.5% of unshifted windows; the Bonferroni KS
rule had no false alarms but missed half of the 4%-darkening windows and most σ 0.4 px blur windows.
Held-out frames come from the same drives as the reference, so the false-alarm rate is optimistic for a
genuinely new day. A first configuration (40-frame windows, 10 bins, 3× stronger shifts) alerted on
99.5% of unshifted windows, because PSI's own sampling noise at that window size is about
(bins − 1) / window ≈ 0.23; it is kept in `results/ablation/drift_*_window40_bins10.*`.

### Pipeline runtime (`results/pipeline/runtime_full_host.json`)
Full profile on the host GPU against the Compose services (Prefect flow `rdqa-pipeline`):

| stage | seconds |
|---|---|
| ingest + QC (529 KITTI frames, 767 episodes, 80 fault-injection copies) | 66.0 |
| auto-label (Grounding DINO tiny + SlimSAM, 246 frames) | 134.6 |
| label quality + mining + simulated review | 6.0 |
| split + dataset build | 6.5 |
| train (baseline eval + 2 fine-tunes x 40 epochs + evals, MLflow logging) | 508.7 |
| gate + ONNX export + parity | 15.4 |
| drift (17 conditions x 200 windows) | 39.2 |
| `dvc commit` + `dvc push` | 3.3 |
| **total** | **779.7** |

This is the second full run of the flow; it reproduced the first run's auto-labels, audit metrics,
mining, review and mAP numbers exactly. Between the two runs the parity rule and the drift
configuration were changed (described above); all gate and drift numbers in this README come from the
second run.

### DVC lineage (`results/dvc/lineage_demo.txt`, `dvc.lock`)
`dvc.yaml` defines the 7 stages; after the flow, `dvc commit` + `dvc push` record the hashes of every
output in `dvc.lock` and upload them to `s3://rdqa-dvc` on MinIO. Round-trip check: the local cache
and `data/datasets` were deleted and restored with `dvc pull`; the dataset tree hash matched
(`3d5a9e97691497ce` before and after). `dvc repro --dry` after changing `autolabel.keep_score` lists
`autolabel` and `dataset` as the stages to rebuild.

### CI
`.github/workflows/ci.yml` runs ruff, pytest and a CPU gate smoke test
(`scripts/ci_gate_smoke.py`: synthetic boxes, YOLOv8n fine-tune on CPU, same gate + ONNX parity code).
The workflow has **not** been run on a hosted runner; `scripts/ci_local.sh` runs the same steps locally
(log: `results/ci/ci_local.log`): ruff clean, 55 tests passed, gate smoke PROMOTED
(synthetic eval: baseline 0.000 vs candidate 0.982 mAP@0.5, `results/ci/gate_smoke.json`; this
says nothing about KITTI).

### Docker Compose run, reduced CPU profile (`results/compose_reduced/`)
`scripts/compose_run.sh` starts MinIO, Postgres, MLflow, Prefect and the review app, then runs the
same Prefect flow inside the one-shot `pipeline` container (CPU; 16 frames per split, 40 episodes,
2 epochs at 320 px), writing to its own Postgres database and bucket. All 7 stages completed in
391.6 s (container wall time 421 s, `results/compose_reduced/pipeline/runtime_reduced_compose.json`);
auto-labelling on CPU took 334 s of that (20.5 s per frame; the container ran PyTorch on one thread).
The gate rejected the reduced candidate and registered it as `rdqa-kitti-yolov8n-reduced` v1 with
alias `rejected-latest`. This run shows the stack works end to end inside containers; its metrics
(16 frames, 8-frame drift windows) are not meaningful and are not quoted elsewhere.

### Kubernetes (kind)
Not executed (see Limitations). `k8s/pipeline-job.yaml` describes the same reduced run as a Job
(`backoffLimit: 0`, resource limits, hostPath mounts provided by `k8s/kind-config.yaml`), and
`scripts/kind_run.sh` creates the cluster, loads the runtime image, connects the node to the Compose
network, applies the Job and saves its logs and duration to `results/kind_reduced/`.

## Dataset shards extension: WebDataset / Parquet packaging, manifests, integrity, schema migration, loader throughput

The same KITTI and LeRobot data packed for training at scale (laptop scale: about 5 GB per packed copy,
at most 19.2 GB of generated shards at once; not petabytes). Code in `src/rdqa/shards/`, full results
and every number below in [`results/shards/SUMMARY.md`](results/shards/SUMMARY.md).

- **Packer** (`packer.py`, `formats.py`, `sources.py`): KITTI samples = camera PNG + LiDAR (`.npy`,
  float32 N x 4) + calibration + 2D reference boxes, 3D tracklet boxes and P12 auto-labels + QC flags;
  LeRobot samples = front and wrist frames + state + action + task + QC flags. Written as WebDataset tar
  and Parquet shards with a target size, deterministic keys (`<dataset>/<drive or episode>/<index>`),
  split-pure shards and no drive/episode in two splits. Same input -> same bytes.
- **Manifest** per dataset version and format (`manifest.json` + `manifest.parquet`): per-shard SHA-256,
  bytes, sample count, key digest, groups, schema version, and lineage (source file digests, P12 MinIO
  object keys, DVC md5 check against `dvc.lock`, code commit). Upload to MinIO with bucket versioning,
  shards first and the manifest last; object version ids go into an upload receipt.
- **Verifier** (`python -m rdqa.shards verify <dir or s3://...>`): recomputes SHA-256, checks sizes,
  reads every shard, compares counts and key digests, finds duplicate keys and split leakage. Exit code
  bitmask: 4 missing, 8 size, 16 checksum, 32 duplicate, 64 unreadable/count, 128 leakage; 3 bad manifest.
- **Schema v1 -> v2** (`schema.py`, `migrate.py`): rename `labels` -> `annotations`, add a backfilled
  `qc_score`. Shard-by-shard rewrite with an atomic checkpoint keyed by source-shard SHA-256: resumable,
  idempotent, incremental. A compatibility reader serves v2 data to v1 readers and v1 data to v2 readers.

| result (source file in `results/shards/`) | value |
|---|---|
| KITTI 7 drives, 1,285 samples -> 28 WebDataset / 28 Parquet shards (`packaging.json`) | 3.46 GB / 3.45 GB, packed in 64.2 s |
| LeRobot 767 episodes, 56,737 frames -> 14 WebDataset / 10 Parquet shards | 1.51 GB / 1.18 GB (tar headers cost 28% on ~23 KB samples) |
| Verify from MinIO, KITTI WebDataset (`verify_s3_v001.json`) | 28 shards, 6.49 s, exit 0 |
| Faults on real KITTI shards, 3 seeds x 2 formats (`fault_demo_kitti.json`) | every fault caught: bit flip 16, truncate 88, drop 4, duplicate sample 32, duplicate shard 32, split leak 160 |
| Migration crash after 3 of 14 shards, resume (`migration_v001_to_v002.json`) | 3 reused, 11 migrated; manifest byte-identical to a clean run; rerun 0.027 s, 0 rewritten |
| Compatibility reader | 56,737 / 56,737 LeRobot and 1,285 / 1,285 KITTI v2 samples read as v1 equal the v1 samples |
| LeRobot from MinIO, 8 workers: per-file vs WebDataset vs Parquet (`throughput_summary.csv`) | 349 vs 4,369 vs 6,224 samples/s |
| KITTI local, 8 workers: WebDataset 512 MB shards (3 shards) vs 16 MB (81 shards) | 149 vs 307 samples/s |

The throughput study (`scripts/shards_study.py`, plots in `results/shards/plots/`) covers num_workers
{0, 1, 2, 4, 8} x {WebDataset, Parquet, one file per field} x 3 shard sizes x {local disk, MinIO}, a
shuffle-buffer sweep and a small GPU step with pin_memory / AMP; 3 timed repeats per config, median and
min-max reported. It ran on a shared laptop under WSL2 (another job was using ~1.6 cores), with a warm
page cache and MinIO on the same machine, so it measures format, request and decode overhead, not disk
or network bandwidth. Main findings: one object per field collapses on S3 for small samples (12.5x to
29x slower than shards), large decode-bound samples barely care about layout locally, and fewer shards
than workers caps throughput (Parquet row groups avoid it). A bug the study found: forked DataLoader
workers shared the parent's boto3 connection pool and corrupted ranged reads; the S3 client is now per
process and those runs were redone.

```bash
docker compose -p rdqa-shards -f docker/shards-minio.yml --env-file .env up -d   # MinIO on :29000
export RDQA_S3_ENDPOINT=http://localhost:29000
python -m rdqa.shards pack kitti --out ~/work/shards --version v001 --target-mb 128 --p12-data data
python -m rdqa.shards upload ~/work/shards/kitti/v001/wds s3://rdqa-shards/datasets/kitti/v001/wds
python -m rdqa.shards verify s3://rdqa-shards/datasets/kitti/v001/wds; echo "exit $?"
python -m rdqa.shards migrate ~/work/shards/kitti/v001/wds ~/work/shards/kitti/v002/wds --workers 4
python scripts/shards_package_demo.py    # the full run recorded in results/shards/
python scripts/shards_study.py           # throughput study (~1 h), then scripts/shards_study_report.py
```

## How to run

Prerequisites: Docker, Python 3.12, an NVIDIA GPU for the full profile (the reduced profile is CPU-only),
the KITTI raw drives listed in `params.yaml`, and a LeRobot v3 dataset folder.

```bash
python3 -m venv ~/venvs/rdqa && source ~/venvs/rdqa/bin/activate
pip install -e ".[ml,ops,dev]"
cp .env.example .env              # set paths to the venv, repo, HF/torch caches and data sources
python -m rdqa.fetch_models       # Grounding DINO tiny, SlimSAM, YOLOv8n from the Hugging Face Hub

docker compose build              # slim runtime image (OS + Python; the venv is bind-mounted)
docker compose up -d minio postgres mlflow prefect review
bash scripts/dvc_setup.sh         # DVC remote = s3://rdqa-dvc on MinIO

# full pipeline on the host GPU, against the Compose services (Prefect UI: http://localhost:14200)
export PREFECT_API_URL=http://localhost:14200/api MLFLOW_TRACKING_URI=http://localhost:15000 \
       MLFLOW_S3_ENDPOINT_URL=http://localhost:19000 AWS_ACCESS_KEY_ID=rdqaadmin AWS_SECRET_ACCESS_KEY=rdqa-secret-key
python -m rdqa.flows.pipeline --profile full --device cuda --dvc

# reduced CPU pipeline as a one-shot Compose service
bash scripts/compose_run.sh

# single stages / DVC
python -m rdqa.cli gate
dvc repro            # rebuilds only stages whose code, params or inputs changed
dvc pull             # fetch versioned datasets and models from MinIO

# review app: http://localhost:18080 ; MLflow: http://localhost:15000 ; MinIO console: http://localhost:19001
bash scripts/ci_local.sh          # lint + tests + gate smoke, as in .github/workflows/ci.yml
python scripts/make_summary.py    # regenerate results/SUMMARY.md
```

Kubernetes (kind): `k8s/kind-config.yaml`, `k8s/pipeline-job.yaml` and `scripts/kind_run.sh` run the
reduced pipeline as a Job against the Compose services. See Limitations: this was not executed here.

## Limitations
- **Small data.** 246 training frames, 119 eval frames from 2 drives, 7 KITTI drives in total. The eval
  set has only 16 pedestrian and 10 cyclist reference boxes, the audit 3 and 9, so per-class numbers for
  those classes are very uncertain (one cyclist box moves cyclist AP by up to 0.1).
- **Reference labels are KITTI's 3D tracklets projected to 2D, standing in for a hand-checked subset.**
  The projected boxes are looser than tight hand-drawn boxes for oblique objects; nothing was checked by
  a person. The review "reviewer" is a script that reads these reference boxes.
- **Hours saved is an estimate** from assumed per-action times, not a measurement.
- **Baseline class mapping** (person → pedestrian, person + bicycle → cyclist) is a heuristic.
- **Dataset shards: laptop scale.** The shard study ran on a few GB on one shared laptop (WSL2, warm page cache,
  MinIO on the same machine); see `results/shards/SUMMARY.md`.
- **The gate rejected the candidate**; no model is promoted to `champion` in this run.
- **Kubernetes Job not executed.** kind needs the `kindest/node` image (~1 GB) and the kind binary, which
  were not downloaded because the shared machine was below its free-disk floor during this build. The
  manifests are validated by a unit test (`tests/test_config_and_manifests.py`) only.
- **Compose images**: upstream MinIO community images are no longer published; the stack uses the
  community-maintained `pgsty/minio` build. The runtime image holds only OS libraries and Python; the
  project virtualenv is bind-mounted (to keep disk use low), so the image is not standalone.
- **GitHub Actions workflow not run on GitHub**; the same steps ran locally via `scripts/ci_local.sh`.
- **Single machine**, shared with other workloads during the runs; timings are indicative only.
- Synthetic drift (darken/fog/blur) is a simple controlled shift; held-out frames are temporally close to
  the reference frames.
- The robot episodes are MuJoCo simulation data.

## Repository layout
```
src/rdqa/            pipeline code (stages, QC, auto-label, metrics, review app, flow)
tests/               pytest unit tests (QC, metrics, drift, gate, review API, manifests)
docker/, docker-compose.yml, k8s/   stack and Job definitions
dvc.yaml, dvc.lock, params.yaml     pipeline definition, lineage, parameters
results/             every number quoted above
scripts/             CI-local, Compose/kind runners, DVC demo, summary generator
```

## License
MIT. KITTI data is under its own license (CC BY-NC-SA 3.0) and is not included in this repository.
