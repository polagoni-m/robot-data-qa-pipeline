#!/usr/bin/env bash
# Runs the same steps as .github/workflows/ci.yml locally (CPU only) and logs them to results/ci/.
# The workflow itself is not run on a hosted runner.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/ci
LOG=results/ci/ci_local.log
: > "$LOG"
status=0
step() {
  local name="$1"; shift
  echo "=== $name: $*" | tee -a "$LOG"
  local t0=$(date +%s)
  if "$@" >> "$LOG" 2>&1; then r=ok; else r=FAILED; status=1; fi
  echo "=== $name: $r ($(( $(date +%s) - t0 ))s)" | tee -a "$LOG"
}
export CUDA_VISIBLE_DEVICES=""   # CPU only, like the hosted runner
step lint ruff check src tests scripts
step unit-tests pytest -q -o addopts="" -p no:cacheprovider
step shards-smoke bash scripts/ci_shards_smoke.sh
step gate-smoke python scripts/ci_gate_smoke.py --workdir runs/ci_smoke --out results/ci/gate_smoke.json
echo "overall: $([ $status -eq 0 ] && echo PASS || echo FAIL)" | tee -a "$LOG"
exit $status
