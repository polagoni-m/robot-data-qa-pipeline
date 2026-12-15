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
# test this checkout, not whatever rdqa an editable install in the active venv points at
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
step lint ruff check src tests scripts
step unit-tests pytest -q -o addopts="" -p no:cacheprovider
step gate-smoke python scripts/ci_gate_smoke.py --workdir runs/ci_smoke --out results/ci/gate_smoke.json
# C++ ROS 2 node (job ros2-node): needs ROS 2 Jazzy and ONNX Runtime in third_party/onnxruntime
if [ -f /opt/ros/jazzy/setup.bash ] && [ -d third_party/onnxruntime ]; then
  step ros2-node bash scripts/ros2_build_test.sh
else
  echo "=== ros2-node: skipped (ROS 2 Jazzy or third_party/onnxruntime missing)" | tee -a "$LOG"
fi
echo "overall: $([ $status -eq 0 ] && echo PASS || echo FAIL)" | tee -a "$LOG"
sed -i "s#$HOME#~#g" "$LOG"   # no home-directory paths in the committed log
exit $status
