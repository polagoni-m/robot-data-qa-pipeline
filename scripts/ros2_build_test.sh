#!/usr/bin/env bash
# Build and test the C++ ROS 2 node (colcon, gtest + launch_testing) against ONNX Runtime in
# third_party/onnxruntime (or $ONNXRUNTIME_ROOT). Build trees go to build_ros/ and install_ros/.
set -eo pipefail
cd "$(dirname "$0")/.."
# ament_cmake runs python3 to parse package.xml and needs the system interpreter (catkin_pkg);
# drop an active virtualenv from PATH so a clean build does not pick up the venv python
if [ -n "${VIRTUAL_ENV:-}" ]; then
  PATH="$(printf %s "$PATH" | tr ':' '\n' | grep -vxF "$VIRTUAL_ENV/bin" | paste -sd: -)"
  unset VIRTUAL_ENV PYTHONHOME
fi
export ONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-$PWD/third_party/onnxruntime}"
source /opt/ros/jazzy/setup.bash
colcon --log-base log_ros build --base-paths ros2 --build-base build_ros --install-base install_ros \
  --cmake-args -DCMAKE_BUILD_TYPE=Release --event-handlers console_direct-
source install_ros/setup.bash
colcon --log-base log_ros test --base-paths ros2 --build-base build_ros --install-base install_ros \
  --event-handlers console_direct- --return-code-on-test-failure
colcon --log-base log_ros test-result --test-result-base build_ros --verbose
