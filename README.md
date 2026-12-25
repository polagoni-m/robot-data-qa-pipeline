# robot-data-qa-pipeline

A local, end-to-end data pipeline for robot and driving data. It ingests LeRobot-format robot
episodes and KITTI camera frames into MinIO (S3 API) with a PostgreSQL catalog and quality checks,
auto-labels frames with **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`) plus **SlimSAM**
(`nielsr/slimsam-50-uniform`, SAM ViT-B pruned to 50%), scores the auto-labels against a reference
subset, mines hard frames into a review queue with a small web review app, versions the train/eval
splits with DVC, fine-tunes YOLOv8n with MLflow tracking, gates promotion on mAP@0.5 and ONNX parity,
and monitors input drift with PSI/KS. A Prefect flow runs all stages; the stack runs in Docker Compose.
A vision-foundation-model extension fine-tunes DINOv2 (linear probe vs LoRA) and SAM's mask decoder on the
same frames, gates them the same way, and serves the exported detector from a batched FastAPI service
and a C++ ONNX Runtime ROS 2 node ([section below](#vision-foundation-models-dinov2-detector-sam-decoder-fine-tune-onnx-serving-resultsvfm)).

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
`.github/workflows/ci.yml` runs ruff, pytest and a CPU gate smoke test
(`scripts/ci_gate_smoke.py`: synthetic boxes, YOLOv8n fine-tune on CPU, same gate + ONNX parity code),
plus a `ros2-node` job that builds and tests the C++ node in a `ros:jazzy-ros-base` container.
The workflow has **not** been run on a hosted runner; `scripts/ci_local.sh` runs the same steps locally
(log: `results/ci/ci_local.log`): ruff clean, 75 pytest tests passed (55 base + 20 VFM, all CPU, tiny
models built from configs, no weight downloads), gate smoke PROMOTED (synthetic eval: baseline 0.000 vs
candidate 0.982 mAP@0.5, `results/ci/gate_smoke.json`; this says nothing about KITTI), and the ROS 2
package: 7 gtest tests (6 passed, the real-model parity test skipped because it needs the exported
weights; it passed when run with them, `results/vfm/ros2/gtest_real_model_parity.log`) and 2
launch_testing tests passed.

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

## Vision foundation models: DINOv2 detector, SAM decoder fine-tune, ONNX serving (`results/vfm/`)

An extension on the same KITTI frames, the same drive split and the same promotion gate as above.
All numbers in this section are copied from [`results/vfm/SUMMARY.md`](results/vfm/SUMMARY.md)
(generated by `scripts/vfm_summary.py` from the JSON files next to it). Hardware: the same laptop
(RTX 4050 Laptop GPU 6 GB, Ryzen 5 8645HS, WSL2); offline experiments, nothing runs on a robot.

**Splits (drive-disjoint, checked in code by `rdqa.vfm.data.assert_drive_disjoint` and a unit test).**
Train: train-pool frames of drives 0009, 0023, 0093 (227 frames; for SAM only the 49 frames of the
review queue); val: drive 0017 (19 frames, the drive P12 already uses for training-time validation);
test: the 119 frames of eval drives 0014 and 0039, i.e. exactly P12's gate eval set.

### DINOv2 detector: linear probe vs LoRA (`results/vfm/det/`, `results/vfm/gate/gate_det.json`)
Why detection and not segmentation: P12's gate scores boxes (AP@0.5 with KITTI ignore regions) and its
baseline is a box detector; KITTI raw has no masks to evaluate a segmentation head against. The model
(`src/rdqa/vfm/dinodet.py`) is DINOv2 ViT-S/14 (or ViT-B/14) on the full 375 x 1242 frame (zero-padded
to 378 x 1246 = 27 x 89 patches) with a single 1x1 conv on the patch tokens predicting, per patch, 3
class-centre logits and 4 box terms (CenterNet-style; focal + GIoU loss). **Linear probe**: backbone
frozen, patch tokens cached once, only the 1x1 conv trains. **LoRA**: the same head plus rank-8 LoRA
(alpha 16) on the query and value projections of all 12 blocks (own implementation,
`src/rdqa/vfm/lora.py`; merged into the weights before export). Same seed, targets, flip augmentation and
selection rule (best val mAP@0.5) for both. Gated candidates train on P12's auto-labels (the same label
set as the YOLOv8n candidate); the `reference` rows train on the projected KITTI boxes of the train drives
and are shown for comparison only (not gated, like P12's reviewed run).

| model | labels | trainable params | train s | mAP@0.5 | car | pedestrian | cyclist | gate |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n COCO zero-shot (P12 gate baseline, recomputed: 0.556) | none | 0 | - | 0.556 | 0.888 | 0.180 | 0.600 | baseline |
| DINOv2 ViT-S linear probe | auto | 2,695 | 20.0 | 0.212 | 0.580 | 0.057 | 0.000 | REJECTED |
| DINOv2 ViT-S LoRA r=8 | auto | 150,151 | 506.8 | 0.255 | 0.668 | 0.065 | 0.033 | REJECTED |
| DINOv2 ViT-B linear probe | auto | 5,383 | 20.7 | 0.270 | 0.692 | 0.017 | 0.100 | REJECTED |
| DINOv2 ViT-B LoRA r=8 | auto | 300,295 | 1197.1 | 0.310 | 0.653 | 0.078 | 0.200 | REJECTED |
| DINOv2 ViT-S linear probe | reference | 2,695 | 19.2 | 0.383 | 0.577 | 0.197 | 0.375 | not gated |
| DINOv2 ViT-S LoRA r=8 | reference | 150,151 | 500.2 | 0.402 | 0.814 | 0.094 | 0.299 | not gated |

**Gate: all four DINOv2 candidates are REJECTED** (rule: beat 0.556 by ≥ 0.02 and pass ONNX parity).
LoRA beats the linear probe for both backbones (ViT-S 0.255 vs 0.212, ViT-B 0.310 vs 0.270), and ViT-B
beats ViT-S, but every DINOv2 model is far below both the zero-shot YOLOv8n baseline (0.556) and P12's
YOLOv8n auto-label fine-tune (0.338). Car AP is 0.58-0.69 against YOLO's 0.89: a single stride-14 head
without multi-scale features localises small and partly hidden cars poorly at IoU 0.5. Training on the
reference boxes instead of the auto-labels raises ViT-S LoRA from 0.255 to 0.402 (car 0.668 → 0.814), so
much of the gap is the auto-labels (almost no cyclist labels, as in P12), the rest is the head. The
validation set is weak: 19 frames whose auto-label val mAP reaches 1.0 after a few epochs, so the selected
epoch is close to arbitrary. The ViT-B candidates also fail the parity rule: the raw box tensor differs by
up to 0.015 px (LoRA) and 0.096 px (probe), more than atol 1e-3 + rtol 1e-3 x |value| allows for some
elements, although the final detections differ by at most 2.5e-3 px (`onnx_parity_dinov2b-*.json`); both
ViT-S candidates pass (max raw box difference 3.3e-3 px for LoRA, 0.018 px for the probe). MLflow registry (local SQLite store under `data/mlflow`, no Compose server needed):
`rdqa-kitti-dinov2s-det` versions 1-4 (versions 3 and 4 are the ViT-B models, registered under the same
name), alias `rejected-latest`.

### SAM mask decoder fine-tune (`results/vfm/sam/sam_decoder_ft.json`, `results/vfm/gate/gate_sam.json`)
SlimSAM-50 (`nielsr/slimsam-50-uniform`, the segmenter P12 auto-labels with). Only the mask decoder
trains (4,058,340 of 27,962,032 parameters); the image encoder and prompt encoder are frozen and the
image embeddings are computed once. Train: the 49 review-queue frames (129 objects), val: drive 0017
(13 objects), test: the 119 eval frames (248 objects: 226 car, 12 pedestrian, 10 cyclist). 16 epochs,
36 s of training on the GPU, best val epoch 5.

**Reference masks (what the IoU is measured against).** KITTI raw has no instance masks. For every
object that P12 counts as a reference box (car/pedestrian/cyclist, ≥ 25 px tall, occlusion ≤ 1,
truncation ≤ 1) with ≥ 30 LiDAR returns: the Velodyne points inside the annotated 3D box (excluding the
bottom 0.15 m as ground), projected into camera 2 with the KITTI calibration, filled as their convex hull,
minus the hulls of nearer objects (`src/rdqa/vfm/refmask.py`). This approximates the silhouette: the hull
fills concave parts, the lowest centimetres are missing, LiDAR and camera see the object from slightly
different places, and no person checked the masks. Box prompts: **tight** = the bounding box of the
reference mask, **cuboid** = P12's reference box (image rectangle of the projected 3D box, looser).

| test (248 objects) | zero-shot mIoU | fine-tuned mIoU | zero-shot share IoU ≥ 0.75 | fine-tuned share IoU ≥ 0.75 |
|---|---|---|---|---|
| tight box prompt (gate metric) | 0.802 | 0.827 | 0.754 | 0.810 |
| cuboid box prompt | 0.775 | 0.811 | 0.669 | 0.782 |

**Gate: PROMOTED** (mIoU 0.8274 vs 0.8024, delta +0.025 ≥ 0.02; ONNX decoder parity passes: max logit
difference 7.6e-4, no binary mask pixel differs). Registered as `rdqa-slimsam-decoder-kitti` version 1,
alias `champion`. The margin is small (just above the 0.02 rule) and the test set is 91% cars; part of the
gain may be the decoder learning the shape of these LiDAR hulls (e.g. filled windows) rather than better
object boundaries. Per class (tight prompts): car 0.825 → 0.846, cyclist 0.597 → 0.685 (10 objects),
pedestrian 0.549 → 0.598 (12 objects).

**The promotion is not robust to the seed** (`results/vfm/verify/seed_sensitivity.json`,
`scripts/vfm_seed_sweep.py`). Re-running the same fine-tune with seeds 1 and 2 gives tight-prompt
deltas of +0.009 and +0.018, both below the 0.02 rule, so the gate would have rejected those runs; a
re-run with the configured seed 7 gives +0.026 (GPU kernels are not bit-deterministic, so it does not
reproduce 0.8274 exactly). Mean over the three seeds: +0.018. The cuboid-prompt gain is consistent
(+0.032 to +0.037). The validation drive has only 13 objects, so epoch selection is noisy.

### ONNX export and serving (`results/vfm/serve/`, `results/vfm/ros2/`)
The promoted SAM decoder is exported (`data/models/vfm/slimsam-decoder-ft.onnx`, parity above) but needs
boxes and the image encoder, so the model served image-in/boxes-out is the best detector that passes the
parity rule: **DINOv2 ViT-S LoRA (auto)**, LoRA merged, ONNX opset 17, dynamic batch axis, 88.5 MB
(rejected by the gate; served to measure the serving path, not as a promoted model).

**FastAPI service with dynamic batching** (`src/rdqa/vfm/serve.py`): requests are decoded in worker
threads and queued; a batcher takes up to `max_batch` images (waiting ≤ 5 ms after the first) and runs one
ONNX Runtime call. Benchmark: `scripts/vfm_bench.py`, 8 concurrent HTTP clients posting eval JPEGs.

| ONNX Runtime CUDA (RTX 4050 Laptop) | p50 ms | p95 ms | images/s |
|---|---|---|---|
| model call, batch 1 | 55.6 | 57.4 | 17.95 |
| model call, batch 2 | 109.8 | 110.8 | 18.20 |
| model call, batch 4 | 230.7 | 232.5 | 17.34 |
| HTTP, max_batch 1 (8 clients) | 464.1 | 469.6 | 17.21 |
| HTTP, max_batch 2 | 455.3 | 463.0 | 17.56 |
| HTTP, max_batch 4 | 472.1 | 481.9 | 16.91 |

| ONNX Runtime CPU (6 threads) | p50 ms | p95 ms | images/s |
|---|---|---|---|
| model call, batch 1 | 814.6 | 850.4 | 1.22 |
| model call, batch 2 | 1508.6 | 1541.9 | 1.33 |
| model call, batch 4 | 2803.9 | 2966.6 | 1.41 |
| model call, batch 8 | 5380.7 | 5510.9 | 1.48 |
| HTTP, max_batch 1 (8 clients) | 6497.2 | 6619.7 | 1.22 |
| HTTP, max_batch 8 (mean batch 4.25) | 6012.0 | 6122.6 | 1.33 |

Batching does **not** raise GPU throughput here: at 2,403 tokens per image one ViT-S forward already
keeps the GPU busy (~56 ms, the same as PyTorch fp32 on this GPU), so a batch of 4 takes 4x as long.
Batch 8 needed more than the 6 GB of GPU memory and was aborted, so the GPU rows stop at 4. On the CPU,
batching raises throughput by 21% for the model call (1.22 → 1.48 images/s at batch 8) and by 9% through the
HTTP service (1.22 → 1.33 images/s at max_batch 8). With 8 clients the HTTP latency is about
8 / throughput (Little's law), so the service rows mostly show queueing. Making batching pay off would need
fewer tokens (a lower input resolution) or FP16/TensorRT, which were not tried.

**C++ ONNX Runtime ROS 2 Jazzy node** (`ros2/rdqa_vfm_detector`): `sensor_msgs/Image` (rgb8/bgr8) in,
`vision_msgs/Detection2DArray` out with the image header; pre/post-processing re-implemented in C++
(zero-pad, 3x3 peak picking, per-class NMS); ONNX Runtime 1.32 C++ API, CPU execution provider.
- Parity vs PyTorch (CPU fp32) on 10 eval frames: max |heat| difference 1.0e-5, max |box| difference
  3.3e-3 px, allclose(atol 1e-3, rtol 1e-3) passes (`cpp_parity.json`; also the gtest
  `RealModel.ParityWithPyTorch`, log in `gtest_real_model_parity.log`).
- On all 119 eval frames the node's published detections give the same mAP@0.5 as the Python path
  (0.2553 vs 0.2553); the detection lists are identical on 119/119 frames (max box difference 6e-5 px)
  (`node_eval.json`).
- Latency (CPU, 6 threads): C++ model call p50 834.7 ms at batch 1 (1.20 images/s; 1.40 images/s at
  batch 8); node callback p50 861.7 ms, p95 1917.4 ms; publish → detections round trip p50 874.5 ms,
  p95 1926.5 ms. The p95 includes slowdowns from other workloads on the shared machine. CPU-only: the C++
  node was not built against the CUDA execution provider.
- Tests: gtest (pre/post-processing, ONNX Runtime C++ vs PyTorch on a 240 kB tiny fixture model with the
  same I/O, dynamic batch) and launch_testing (starts the node, publishes an image, checks classes,
  scores, boxes and the exit code). CI builds and tests it in a `ros:jazzy-ros-base` container with
  ONNX Runtime from its NuGet package; no model weights are downloaded.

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

Vision foundation model extension (GPU for training; weights `facebook/dinov2-small`, `facebook/dinov2-base`
and `nielsr/slimsam-50-uniform` come from the Hugging Face Hub, all public and ungated):

```bash
python scripts/vfm_train_det.py --methods probe lora --label-sets auto reference      # DINOv2 ViT-S
python scripts/vfm_train_det.py --methods probe lora --backbone facebook/dinov2-base --prefix dinov2b --summary summary_vitb.json
python scripts/vfm_train_sam.py                                                       # SAM decoder only
python scripts/vfm_gate.py --det dinov2-probe-auto dinov2-lora-auto dinov2b-probe-auto dinov2b-lora-auto
# serving (ONNX Runtime GPU: onnxruntime-gpu installed with pip --target into third_party/ort-gpu)
RDQA_VFM_ONNX=data/models/vfm/dinov2-lora-auto.onnx uvicorn rdqa.vfm.serve:create_app --factory --port 18090
curl --data-binary @frame.jpg http://localhost:18090/detect
source scripts/ort_gpu_env.sh && python scripts/vfm_bench.py --onnx data/models/vfm/dinov2-lora-auto.onnx --provider cuda --batches 1 2 4
# C++ node: ONNX Runtime C/C++ package (headers + libonnxruntime.so) in third_party/onnxruntime or $ONNXRUNTIME_ROOT
bash scripts/ros2_build_test.sh                     # colcon build + gtest + launch_testing
ros2 launch rdqa_vfm_detector detector.launch.py model_path:=$PWD/data/models/vfm/dinov2-lora-auto.onnx
bash scripts/ros2_node_eval.sh                      # node on the 119 eval frames, scored like the Python path
python scripts/vfm_summary.py                       # regenerate results/vfm/SUMMARY.md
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
- **VFM extension.** The SAM reference masks are LiDAR convex hulls, not hand-drawn masks, and the
  promoted decoder clears the 0.02 margin by 0.005 with the configured seed and misses it with seeds 1 and 2
  (+0.009, +0.018; `results/vfm/verify/seed_sensitivity.json`). The DINOv2 runs use one seed each and a
  19-frame validation drive that saturates; re-running the ViT-S linear probe with seeds 1 and 2 gives
  0.269 and 0.144 (0.212 with seed 7), so the linear-probe-vs-LoRA gaps (0.04 mAP) are within seed noise. No full fine-tune, no FP16/TensorRT export, no lower-resolution variant; the served
  detector is a gate-rejected model; the C++ node runs ONNX Runtime on the CPU only; the promoted SAM
  decoder is exported and parity-checked but not served. The VFM MLflow runs use a local SQLite store, not
  the Compose MLflow server.

## Repository layout
```
src/rdqa/            pipeline code (stages, QC, auto-label, metrics, review app, flow)
src/rdqa/vfm/        DINOv2 detector + LoRA, SAM decoder fine-tune, reference masks, ONNX export, FastAPI service
ros2/rdqa_vfm_detector/  C++ ONNX Runtime ROS 2 node, gtest, launch_testing, tiny fixture model
tests/               pytest unit tests (QC, metrics, drift, gate, review API, manifests, VFM)
docker/, docker-compose.yml, k8s/   stack and Job definitions
dvc.yaml, dvc.lock, params.yaml     pipeline definition, lineage, parameters
results/             every number quoted above
scripts/             CI-local, Compose/kind runners, DVC demo, summary generator
```

## License
MIT. KITTI data is under its own license (CC BY-NC-SA 3.0) and is not included in this repository.
