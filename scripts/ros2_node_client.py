"""Publish KITTI eval frames to the C++ detector node one at a time and record what comes back.

Runs with the ROS 2 Python (source /opt/ros/jazzy/setup.bash), not the project venv. For each frame:
publish sensor_msgs/Image (rgb8), wait for the Detection2DArray with the same stamp, record the
round-trip time (publish -> detections received, same machine, default DDS) and the detections.

Usage: scripts/ros2_node_eval.sh (starts the node, runs this client, scores the output).
"""

import argparse
import json
import time

import cv2
import rclpy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-file", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()
    fids = [line.strip() for line in open(args.frames_file) if line.strip()]
    rclpy.init()
    node = rclpy.create_node("vfm_eval_client")
    got = {}
    node.create_subscription(Detection2DArray, "detections",
                             lambda m: got.__setitem__((m.header.stamp.sec, m.header.stamp.nanosec), m), 10)
    pub = node.create_publisher(Image, "image", 10)
    t_wait = time.time() + 30
    while pub.get_subscription_count() == 0 and time.time() < t_wait:
        rclpy.spin_once(node, timeout_sec=0.1)
    preds, rtt = {}, []
    for k, f in enumerate(fids):
        bgr = cv2.imread(f"{args.image_dir}/{f.replace('/', '__')}.jpg", cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        msg = Image(height=rgb.shape[0], width=rgb.shape[1], encoding="rgb8", step=rgb.shape[1] * 3,
                    data=rgb.tobytes())
        msg.header.frame_id = "camera_2"
        msg.header.stamp.sec, msg.header.stamp.nanosec = 1000 + k, 0
        key = (1000 + k, 0)
        t0 = time.perf_counter()
        pub.publish(msg)
        deadline = time.time() + args.timeout
        while key not in got and time.time() < deadline:
            rclpy.spin_once(node, timeout_sec=0.01)
        if key not in got:
            raise SystemExit(f"no detections for {f}")
        rtt.append(1000 * (time.perf_counter() - t0))
        m = got.pop(key)
        preds[f] = []
        for d in m.detections:
            cx, cy, w, h = d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y
            preds[f].append({"cls": d.results[0].hypothesis.class_id, "score": d.results[0].hypothesis.score,
                             "box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]})
    node.destroy_node()
    rclpy.shutdown()
    json.dump({"preds": preds, "round_trip_ms": rtt}, open(args.out, "w"))
    print(f"{len(preds)} frames")


if __name__ == "__main__":
    main()
