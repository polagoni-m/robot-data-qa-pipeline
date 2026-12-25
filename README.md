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
Known faults were injected into copies of items that had already passed every check; the same checks then ran
unchanged. The clean-copy rows show that a repeat check gives the same answer. The false-alarm evidence is the
full source data, described below the table.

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

On the untouched source data (529 KITTI frames and 767 episodes) the checks flagged one item: episode 196, whose wrist-camera video frame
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
`.github/workflows/ci.yml` runs ruff, pytest (with a `postgres:16-alpine` service container for the SQL
label checks) and a CPU gate smoke test
(`scripts/ci_gate_smoke.py`: synthetic boxes, YOLOv8n fine-tune on CPU, same gate + ONNX parity code).
The workflow has **not** been run on a hosted runner; `scripts/ci_local.sh` runs the same steps locally
(log: `results/ci/ci_local.log`): ruff clean, 74 tests passed (including the label-QA SQL tests against
PostgreSQL; that log predates the ego-velocity fix, after which `pytest` passes 80 tests), gate smoke PROMOTED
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

## AV label QA extension: scenario tags, 3D-label checks in SQL, dataset balance (KITTI tracklets)

An offline analysis of the **3D tracked labels** that ship with the same 7 KITTI raw drives: 15,391
label rows (one per object per frame), 448 tracks, 2,567 frames at 10 Hz. Ego motion comes from the
drives' OXTS packets, except the ego velocity of drive 0093, which is measured by LiDAR scan matching
because its OXTS velocity is wrong (see below). Run with `python scripts/av_label_qa.py`; every number below is copied from
[`results/av_label_qa/REPORT.md`](results/av_label_qa/REPORT.md) and the files it names.

- **Taxonomy + tagger:** [`configs/scenario_taxonomy.yaml`](configs/scenario_taxonomy.yaml),
  [`docs/scenario_taxonomy.md`](docs/scenario_taxonomy.md) (tag definitions and how TTC is computed),
  `src/rdqa/avqa/tagger.py`.
- **Annotation guideline:** [`docs/annotation_guideline.md`](docs/annotation_guideline.md): classes,
  cuboid fitting, occlusion/truncation, consistency rules across frames, edge cases, and which SQL check
  tests which rule.
- **Label checks:** `src/rdqa/avqa/sql/*.sql`, run on PostgreSQL 16 (`postgres:16-alpine`, the image of
  the Compose `postgres` service, started as a separate container for this run). Window functions over
  `PARTITION BY drive, track_id ORDER BY frame` with `LAG`/`LEAD`.
- **Error injector:** `src/rdqa/avqa/inject.py`, seeded, one error per track, 30 errors per type per
  seed, 5 seeds.

### Label checks vs injected errors (`results/av_label_qa/check_scores.csv`)
Pooled over seeds 0-4. A flag counts as correct only on the exact (drive, track, frame) row the error
was put in; every other flag counts against precision, including flags on rows that the same check
also flags in the unmodified labels. "Flags on clean labels" is the same check on the unmodified KITTI
labels (15,391 rows): unreviewed suspicions, not confirmed errors.

| check | target error | injected rows | precision | recall | recall range over seeds | flags on clean labels (unreviewed) |
|---|---|---|---|---|---|---|
| class_flicker | class changed on 1 frame | 150 | 1.000 | 1.000 | 1.000-1.000 | 0 |
| size_jump | l/w/h × (1 ± 5-50%) on 1-3 frames | 294 | 1.000 | 0.918 | 0.831-0.984 | 0 |
| track_gap | 1-3 frames deleted | 150 | 1.000 | 1.000 | 1.000-1.000 | 0 |
| id_switch | track split into a new ID | 150 | 0.987 | 1.000 | 1.000-1.000 | 0 |
| teleport_speed | 1 frame moved 0.3-8 m | 150 | 1.000 | 0.473 | 0.433-0.567 | 0 |
| position_spike | 1 frame moved 0.3-8 m | 150 | 0.964 | 0.880 | 0.800-0.933 | 1 |
| heading_flip | yaw turned 90-180° on 1 frame | 150 | 1.000 | 1.000 | 1.000-1.000 | 0 |
| duplicate_track | 3-8 frames copied 5-100 cm away | 769 | 0.998 | 0.750 | 0.673-0.800 | 0 |

Misses are the small errors, by design of the injector (`recall_by_magnitude.csv`, any check): size
changes below 10% 0 of 21, position offsets below 0.5 m 0 of 5 and 0.5-1 m 1 of 14, duplicates
0.75-1.0 m away 27 of 198; every position offset of 1 m or more and every size change of 20% or more
was flagged. The speed rule alone finds 47% of the position errors and the interpolation (spike) rule
88%. The heading threshold could go down to 30° without a single flag on the clean labels
(`heading_threshold_sweep.csv`). The checks take 11-45 ms each on the 15,391 clean rows.

The KITTI labels themselves are very smooth (one size and one class per tracklet), so the discrete
checks find nothing on them. On the unmodified labels one row is flagged (`clean_label_flags.csv`): a car
in drive 0009 lies 1.01 m off its interpolated path (limit 1.0 m); it was not checked against the images.

The other findings are upstream of the labels, in drive 0093's OXTS data. Its GPS position jumps (implied
speed 89.6 m/s at frame 153, `oxts_gps_jumps.json`), so the world frame integrates velocities instead of
using the GPS position. Its OXTS velocity is wrong too: around frame 153 it reports 7.3 m/s sideways, and
around frame 271 a negative forward velocity while the car drives forward. ICP between consecutive
Velodyne scans gives the velocity instead where OXTS and LiDAR disagree by more than 1.0 m/s (median over
every 10th scan pair): 3.53 m/s in drive 0093, 0.05-0.27 m/s in the other six drives
(`ego_velocity_check.json`). With the OXTS velocity, five 0093 tracks (three pedestrians at ~11.7 m/s,
two sitting people) were flagged as moving too fast for their class; with the LiDAR velocity none are.

### Scenario tags (`results/av_label_qa/scenario_tag_distribution.csv`)
| tag | frames | share of 2,567 | events | drives (of 7) |
|---|---|---|---|---|
| lead_vehicle_following | 862 | 33.6% | 51 | 6 |
| vru_present | 524 | 20.4% | 15 | 5 |
| oncoming_traffic | 523 | 20.4% | 14 | 5 |
| crossing_traffic | 140 | 5.5% | 7 | 4 |
| vru_in_path | 132 | 5.1% | 7 | 3 |
| ego_yielding_candidate | 60 | 2.3% | 2 | 2 |
| vru_crossing | 59 | 2.3% | 12 | 3 |
| cut_in | 33 | 1.3% | 3 | 1 |
| ttc<1.5s | 15 | 0.6% | 4 | 2 |
| left_turn_across_oncoming | 5 | 0.2% | 1 | 1 |

Right-of-way tags are motion proxies (no map or signal state). TTC is the constant-velocity time to close
the gap to the nearest in-path object (the path predicted as an arc from the yaw rate); the derivation is
in `docs/scenario_taxonomy.md`. The cut-in tag fired for 3 vehicles, all in drive 0093 (`cut_in_events.csv`); they were not reviewed against the images.

### Dataset balance (`results/av_label_qa/balance.json`, `REPORT.md`, plots in `results/av_label_qa/plots/`)
| distribution (all 7 drives) | n | majority share | imbalance ratio (max/min) | normalized entropy | effective categories |
|---|---|---|---|---|---|
| class, label rows (8 classes) | 15,391 | 0.839 (Car) | 253.06 | 0.327 | 1.97 |
| class, tracks | 448 | 0.846 | 379.0 | 0.329 | 1.98 |
| distance bin (5) | 15,391 | 0.380 | 8.09 | 0.882 | 4.14 |
| occlusion level (4) | 15,391 | 0.424 | 32.15 | 0.784 | 2.97 |
| TTC bin, in-path rows (6) | 1,543 | 0.299 | 30.8 | 0.877 | 4.81 |
| scenario tags (14) | 3,098 tag-frames | 0.278 | 172.4 | 0.824 | 8.79 |

Cars are 84% of the label rows; there are 15 pedestrian, 8 cyclist and 2 sitting-person tracks in total.
42% of the rows are largely occluded. Comparing the P12 detector splits (`scenario_tags_by_split.csv`,
Jensen-Shannon divergence base 2, train pool vs eval): the class mix is close (0.022), the scenario mix is
not (tags 0.159, TTC bins 0.319). The train pool has no `not_closing` and no `ttc>=10s` frames,
the eval drives 26.9% and 11.8%: the eval set is mostly following traffic at speed, the train pool urban
streets with parked cars. Lead-vehicle following is 18.7% of train-pool frames and 52.9% of eval frames.
The eval set has no cut-in frames.

## How to run

Prerequisites: Docker, Python 3.12, an NVIDIA GPU for the full profile (the reduced profile is CPU-only),
the KITTI raw drives listed in `params.yaml`, and a LeRobot v3 dataset folder.

```bash
python3 -m venv ~/venvs/rdqa && source ~/venvs/rdqa/bin/activate
pip install -e ".[ml,ops,dev]"
REPO_ROOT=$PWD envsubst '${HOME} ${REPO_ROOT}' < .env.example > .env   # then adjust venv, HF/torch cache and data paths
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

# AV label QA (needs the OXTS packets and Velodyne scans of the drives and a PostgreSQL server; ~6 min, mostly ICP)
docker run -d --name rdqa-avqa-pg -p 15434:5432 -e POSTGRES_USER=rdqa -e POSTGRES_PASSWORD=rdqa \
       -e POSTGRES_DB=rdqa_avqa postgres:16-alpine
export RDQA_KITTI_OXTS_ROOT=~/data/av/kitti_raw_e2 RDQA_AVQA_DB_URL=postgresql://rdqa:rdqa@localhost:15434/rdqa_avqa
python scripts/av_label_qa.py     # writes results/av_label_qa/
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
- **AV label QA**: the injected errors are synthetic and isolated (one per track); real label errors can
  be correlated or span whole tracks, so the precision/recall above measure the checks on known error
  shapes, not the error rate of KITTI. The flags on the clean KITTI labels were not reviewed against the
  images. Scenario tags are kinematic proxies from tracklets + OXTS (no map, no signals), checked on
  synthetic scenes only; tracklets cover the front camera view, so objects beside and behind the ego are
  mostly missing. 7 drives from one day and city: the balance numbers describe this sample, not driving
  in general. Drive 0093's ego velocity comes from point-to-point ICP on every second Velodyne scan
  (5 Hz, the scans kept locally), interpolated to 10 Hz; its error was not measured against ground truth.
  In the six drives that keep the OXTS velocity, the ICP and OXTS velocities differ by 0.05-0.27 m/s (median).

## Repository layout
```
src/rdqa/            pipeline code (stages, QC, auto-label, metrics, review app, flow)
src/rdqa/avqa/       AV label QA: 3D labels + ego poses, scenario tagger, SQL checks, error injector, balance
configs/, docs/      scenario taxonomy (YAML), taxonomy notes, 3D annotation guideline
tests/               pytest unit tests (QC, metrics, drift, gate, review API, manifests, label QA)
docker/, docker-compose.yml, k8s/   stack and Job definitions
dvc.yaml, dvc.lock, params.yaml     pipeline definition, lineage, parameters
results/             every number quoted above
scripts/             CI-local, Compose/kind runners, DVC demo, summary generator, av_label_qa.py
```

## License
MIT. KITTI data is under its own license (CC BY-NC-SA 3.0) and is not included in this repository.
