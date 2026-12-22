# Design notes

These notes summarise the pipeline, the formulas the code implements and where each headline number comes from.
The full result tables are in the [README](../README.md) and in [`results/SUMMARY.md`](../results/SUMMARY.md).

## What it does

`rdqa` is a local data pipeline for robot episodes and driving frames. It ingests LeRobot-format episodes (767
MuJoCo simulation recordings from the `vla-manipulation` project) and a few hundred KITTI raw camera frames into
MinIO with a PostgreSQL catalog, runs quality checks, auto-labels frames with Grounding DINO tiny plus SlimSAM,
scores those labels against KITTI's own 3D tracklets projected to 2D, mines hard frames into a review queue,
versions the splits with DVC, fine-tunes YOLOv8n with MLflow tracking, gates promotion on mAP@0.5 and ONNX parity,
and monitors input drift with PSI and KS. The robot episodes are simulated; the KITTI frames are recorded data. No
person reviewed any labels: the "reviewer" is a script that reads the KITTI reference boxes. Everything ran on one
laptop with an RTX 4050 Laptop GPU under WSL2.

## How it works

```mermaid
flowchart LR
    K[KITTI raw drives] --> ING[ingest + QC<br/>ingest.py, qc.py, kitti.py]
    L[LeRobot v3 episodes] --> ING
    F[fault injection<br/>faults.py] --> ING
    ING --> S3[(MinIO<br/>storage.py)]
    ING --> PG[(Postgres catalog<br/>catalog.py)]
    ING --> AL[auto-label<br/>autolabel.py]
    AL --> LQ[label quality<br/>labelquality.py + metrics.py]
    LQ --> MI[hard-sample mining<br/>mining.py]
    MI --> RQ[review queue<br/>review/app.py, service.py]
    RQ --> OR[scripted reviewer<br/>review/oracle.py]
    OR --> DS[split + YOLO dataset<br/>dataset.py, dvc.yaml]
    DS --> TR[train + evaluate<br/>train.py, evaluate.py]
    TR --> MLF[(MLflow)]
    TR --> GT{gate<br/>gate.py}
    GT --> ONNX[ONNX export + parity]
    GT --> MLF
    TR --> DR[drift monitor<br/>drift.py]
    PF[Prefect flow<br/>flows/pipeline.py] -.-> ING & AL & LQ & MI & DS & TR & GT & DR
```

Stages:

1. **Ingest and QC.** [`src/rdqa/ingest.py`](../src/rdqa/ingest.py) reads the sources and writes objects to MinIO
   through [`src/rdqa/storage.py`](../src/rdqa/storage.py) and rows to Postgres through
   [`src/rdqa/catalog.py`](../src/rdqa/catalog.py). [`src/rdqa/qc.py`](../src/rdqa/qc.py) checks episodes (schema,
   dropped frames, timestamp gaps and monotonicity, action range, finite values, video decode) and frames (decode,
   size, blur, exposure, duplicate bytes). [`src/rdqa/faults.py`](../src/rdqa/faults.py) injects known faults into
   copies of clean items so the checks can be scored.
2. **Reference boxes.** [`src/rdqa/kitti.py`](../src/rdqa/kitti.py) parses the tracklet XML and the calibration
   files and projects each 3D box into camera 2; small, occluded, truncated and look-alike objects become ignore
   regions.
3. **Auto-label.** [`src/rdqa/autolabel.py`](../src/rdqa/autolabel.py) runs Grounding DINO tiny with text prompts
   per class, then SlimSAM on each box to get a mask and its fill ratio.
4. **Label quality and mining.** [`src/rdqa/labelquality.py`](../src/rdqa/labelquality.py) scores a seeded 30 %
   audit subset with [`src/rdqa/metrics.py`](../src/rdqa/metrics.py) and picks per-class keep thresholds by best F1.
   [`src/rdqa/mining.py`](../src/rdqa/mining.py) ranks frames by a priority score and queues the top 20 %.
5. **Review.** [`src/rdqa/review/app.py`](../src/rdqa/review/app.py) (FastAPI) and
   [`src/rdqa/review/static/index.html`](../src/rdqa/review/static/index.html) let a reviewer accept, fix, delete
   or add boxes; [`src/rdqa/review/service.py`](../src/rdqa/review/service.py) writes the corrections.
   [`src/rdqa/review/oracle.py`](../src/rdqa/review/oracle.py) is the scripted reviewer used for the numbers and
   also computes the hours-saved estimate.
6. **Dataset and training.** [`src/rdqa/dataset.py`](../src/rdqa/dataset.py) builds drive-level splits in YOLO
   format; [`dvc.yaml`](../dvc.yaml) declares the stages. [`src/rdqa/train.py`](../src/rdqa/train.py) fine-tunes
   YOLOv8n and [`src/rdqa/evaluate.py`](../src/rdqa/evaluate.py) scores the baseline and candidates with the
   project's own AP evaluator.
7. **Gate.** [`src/rdqa/gate.py`](../src/rdqa/gate.py) applies the promotion rule, exports ONNX, checks parity
   against PyTorch and sets an MLflow registry alias.
8. **Drift.** [`src/rdqa/drift.py`](../src/rdqa/drift.py) extracts per-frame features, applies synthetic shifts and
   runs windowed PSI and KS tests.
9. **Orchestration.** [`src/rdqa/flows/pipeline.py`](../src/rdqa/flows/pipeline.py) is the Prefect flow;
   [`src/rdqa/stages.py`](../src/rdqa/stages.py) records stage runs; [`docker-compose.yml`](../docker-compose.yml)
   starts MinIO, Postgres, MLflow, Prefect and the review app.

## Key equations

**IoU** ([`src/rdqa/metrics.py`](../src/rdqa/metrics.py), `iou_matrix`), for boxes $[x_1, y_1, x_2, y_2]$:

$$\mathrm{IoU}(a, b) = \frac{|a \cap b|}{|a| + |b| - |a \cap b|}$$

A prediction is a true positive if it matches an unused, non-ignored reference box with IoU $\ge 0.5$ (greedy, in
descending score order, `match_frame`); a prediction that only overlaps an ignore region is dropped, not counted.

**Precision, recall, F1 at a score threshold** (`prf_at`), with $TP$, $FP$ counted over predictions with score
$\ge t$ and $N_{gt}$ the non-ignored reference boxes:

$$P = \frac{TP}{TP + FP}, \qquad R = \frac{TP}{N_{gt}}, \qquad F_1 = \frac{2PR}{P + R}$$

**All-point interpolated AP** (`voc_ap`): with the precision envelope $\hat p(r) = \max_{r' \ge r} p(r')$ and the
recall points $r_k$ where recall changes,

$$\mathrm{AP} = \sum_k (r_{k+1} - r_k)\,\hat p(r_{k+1})$$

mAP@0.5 is the mean of the per-class AP over car, pedestrian and cyclist.

**Mining priority** ([`src/rdqa/mining.py`](../src/rdqa/mining.py), `frame_signals`):

$$\text{priority} = n_{\text{uncertain}} + n_{\text{loose}} + n_{\text{disagree}}$$

$n_{\text{uncertain}}$ counts labels with score in $[0.25, 0.45)$; $n_{\text{loose}}$ counts kept labels whose SAM
mask fills less than 0.35 of the box; $n_{\text{disagree}}$ counts boxes (either side) with no same-class partner at
IoU $\ge 0.5$ between the auto-labels and a COCO YOLOv8n run. Thresholds are in [`params.yaml`](../params.yaml).

**Population Stability Index** ([`src/rdqa/drift.py`](../src/rdqa/drift.py), `psi`), with quantile bins taken from
the reference sample, $r_i$ and $c_i$ the reference and current bin fractions (clipped at $10^{-4}$):

$$\mathrm{PSI} = \sum_i (c_i - r_i)\,\ln\frac{c_i}{r_i}$$

**Window alert rule** (`window_alert`): over $m$ features, alert if $\max_k \mathrm{PSI}_k > 0.25$, or (second rule)
if any two-sample KS p-value $p_k < \alpha / m$ with $\alpha = 0.01$ (Bonferroni). Nine features are used, so the KS
threshold is $0.01/9$.

**Promotion rule** ([`src/rdqa/gate.py`](../src/rdqa/gate.py), `decide` and `parity`): promote only if

$$\mathrm{mAP}_{cand} - \mathrm{mAP}_{base} \ge 0.02 \quad\text{and}\quad |y_{pt} - y_{ort}| \le a + r\,|y_{pt}| \;\;\forall \text{ elements}$$

with $a = r = 10^{-3}$ on the raw head outputs of PyTorch ($y_{pt}$) and ONNX Runtime ($y_{ort}$).

**Hours-saved estimate** ([`src/rdqa/review/oracle.py`](../src/rdqa/review/oracle.py), `run`), with the assumed
per-action times from `review_estimate` in `params.yaml` (5 s per frame, 10 s per drawn box, 2 s per accept or
delete, 5 s per fix):

$$t_{\text{manual}} = 5N_{\text{frames}} + 10N_{\text{boxes}}, \qquad
t_{\text{assisted}} = 5N_{\text{queued}} + 2(N_{\text{accept}} + N_{\text{delete}}) + 5N_{\text{fix}} + 10N_{\text{add}}$$

## Design choices

- **Drive-level splits over random frame splits**, because consecutive KITTI frames are near-duplicates; random
  splits would leak the eval scene into training. No drive is in more than one of train, eval and newsite.
- **Projected KITTI tracklets as the reference over unlabelled audit frames**, because no hand-labelled subset was
  available; ignore regions for small, occluded, truncated and look-alike objects keep the projection's known
  weaknesses from counting as auto-label errors.
- **Per-class keep thresholds chosen by best F1 on the audit subset over one global threshold**, because the
  classes behave very differently (cars are labelled well, pedestrians produce many false positives). An earlier
  global-threshold run is kept in [`results/ablation/`](../results/ablation/).
- **A margin rule against a zero-shot baseline over "promote the latest model"**, so a candidate must beat COCO
  YOLOv8n by at least 0.02 mAP@0.5; mean AP over classes means a model that breaks a rare class is rejected even if
  the frequent class improves.
- **An `np.allclose`-style ONNX parity rule over an absolute-only tolerance**, because the head outputs box
  coordinates of up to 960 px; an absolute 1e-3 rule failed on a 1.4e-3 px difference. The failed run is kept in
  [`results/ablation/onnx_parity_abs_only_rule.json`](../results/ablation/onnx_parity_abs_only_rule.json).
- **Windows of 50 frames and 5 PSI bins over 40 frames and 10 bins**, because PSI's own sampling noise at the
  smaller setting is about $(\text{bins}-1)/\text{window} \approx 0.23$, close to the 0.25 threshold, and 99.5 % of
  unshifted windows alerted. Both PSI and a Bonferroni KS rule are reported because they trade false alarms for
  sensitivity differently.
- **Prefect plus DVC over a single script**, so stages can be re-run alone (`python -m rdqa.cli`) and `dvc repro`
  rebuilds only stages whose code, params or inputs changed.

## Limits and assumptions

- Small data: 246 training frames, 119 eval frames from 2 drives; the eval set has 16 pedestrian and 10 cyclist
  boxes and the audit subset 3 and 9, so those per-class numbers are very uncertain.
- Reference labels are projected 3D tracklets, not hand-drawn boxes, and nothing was checked by a person. The
  review numbers come from a scripted reviewer that reads those reference boxes.
- The hours-saved figure is an estimate from assumed per-action times; no one was timed.
- The baseline class mapping (person to pedestrian, person plus bicycle to cyclist) is a heuristic.
- The gate rejected the candidate; no model is promoted to `champion`.
- The Kubernetes Job (`k8s/`) was not executed; the manifests are only checked by a unit test.
- Injected QC faults are simple and few (3 per type); they show the checks work, not a detection rate.
- Drift shifts (darken, fog, blur) are synthetic; held-out frames come from the same drives as the reference, so
  the false-alarm rate is optimistic. Windows overlap, so the 200 windows are not independent samples.
- CI runs lint, unit tests and a synthetic CPU gate smoke test, not the KITTI pipeline.
- One shared machine; timings are indicative only. The robot episodes are MuJoCo simulation data.

## Where the numbers come from

| Result | Value | Produced by | Output file |
|---|---|---|---|
| Injected faults detected | 3 of 3 per fault type, 0 of 25 clean copies flagged | `faults.py`, `qc.py` (ingest stage) | [`results/qc/fault_injection_table.csv`](../results/qc/fault_injection_table.csv) |
| Defect in source data | episode 196, video frame 14199 does not decode | `qc.py` | [`results/qc/ingest_summary.json`](../results/qc/ingest_summary.json) |
| Auto-label P / R / F1 at 0.45 | 0.851 / 0.848 / 0.849 | `labelquality.py` | [`results/autolabel/label_quality.json`](../results/autolabel/label_quality.json) |
| Queue error rate vs random queue | 2.449 vs 1.61 errors per frame; Spearman 0.5031 | `mining.py` | [`results/autolabel/mining.json`](../results/autolabel/mining.json) |
| Queued-frame F1 after scripted review | 0.6685 to 0.9963 | `review/oracle.py` | [`results/autolabel/review_simulation.json`](../results/autolabel/review_simulation.json) |
| Hours saved (estimate) | 4.416 h; 1.813 h to 4.744 h by box count | `review/oracle.py`, `scripts/hours_estimate_sensitivity.py` | [`results/autolabel/hours_estimate_sensitivity.json`](../results/autolabel/hours_estimate_sensitivity.json) |
| Baseline vs candidate mAP@0.5 | 0.556 vs 0.338 (delta -0.2178), REJECTED | `train.py`, `evaluate.py`, `gate.py` | [`results/train/train_summary.json`](../results/train/train_summary.json), [`results/gate/gate.json`](../results/gate/gate.json) |
| Reviewed-label fine-tune mAP@0.5 | 0.462 | `train.py` | [`results/train/train_summary.json`](../results/train/train_summary.json) |
| ONNX parity | max abs diff 1.4e-3, mAP 0.3383 vs 0.3385 | `gate.py` (`parity`) | [`results/gate/onnx_parity.json`](../results/gate/onnx_parity.json) |
| Drift false-alarm rate | PSI 0.045, KS 0.000 | `drift.py` | [`results/drift/drift_table.csv`](../results/drift/drift_table.csv) |
| Full pipeline runtime | 779.7 s | `flows/pipeline.py` | [`results/pipeline/runtime_full_host.json`](../results/pipeline/runtime_full_host.json) |
| Reduced Compose run | 7 stages in 391.6 s | `scripts/compose_run.sh` | [`results/compose_reduced/pipeline/runtime_reduced_compose.json`](../results/compose_reduced/pipeline/runtime_reduced_compose.json) |
| DVC round trip | tree hash `3d5a9e97691497ce` before and after | `scripts/dvc_lineage_demo.sh` | [`results/dvc/lineage_demo.txt`](../results/dvc/lineage_demo.txt) |
| CI-local | 55 tests passed, gate smoke PROMOTED on synthetic data | `scripts/ci_local.sh`, `scripts/ci_gate_smoke.py` | [`results/ci/ci_local.log`](../results/ci/ci_local.log), [`results/ci/gate_smoke.json`](../results/ci/gate_smoke.json) |
