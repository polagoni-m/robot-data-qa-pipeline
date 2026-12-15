#!/usr/bin/env bash
# Run the C++ detector node on all 119 eval frames (CPU ONNX Runtime) and score its output.
# usage: scripts/ros2_node_eval.sh [model.onnx] [intra_op_threads]
set -eo pipefail
cd "$(dirname "$0")/.."
ONNX="$(realpath "${1:-data/models/vfm/dinov2-lora-auto.onnx}")"
THREADS="${2:-6}"
VENV_PY="${VENV_PY:-$HOME/venvs/rdqa/bin/python}"
mkdir -p runs/ros2 results/vfm/ros2
"$VENV_PY" -c "import json; ids = sorted(json.load(open('data/datasets/kitti_eval/eval_reference.json'))); open('runs/ros2/eval_frames.txt', 'w').write(chr(10).join(ids) + chr(10))"
set +u
source /opt/ros/jazzy/setup.bash
source install_ros/setup.bash
rm -f runs/ros2/node_stats.json
install_ros/rdqa_vfm_detector/lib/rdqa_vfm_detector/detector_node --ros-args -p model_path:="$ONNX" -p score_threshold:=0.05 \
  -p intra_op_threads:="$THREADS" -p stats_path:="$PWD/runs/ros2/node_stats.json" &
NODE=$!
python3 scripts/ros2_node_client.py --frames-file runs/ros2/eval_frames.txt \
  --image-dir data/datasets/kitti_eval/images/eval --out runs/ros2/node_client.json
kill -INT "$NODE"
wait "$NODE" || true
PYTHONPATH="$PWD/src" "$VENV_PY" scripts/vfm_node_eval.py --onnx "$ONNX" --client runs/ros2/node_client.json \
  --stats runs/ros2/node_stats.json --threads "$THREADS"
