"""Score the C++ ROS 2 node's detections on the eval frames and compare them with the Python path.

Inputs: the client output of scripts/ros2_node_client.py and the node's stats file. The same frames go
through the Python ONNX Runtime path (rdqa.vfm.serve.OrtRunner + postprocess, same thresholds) so the
two implementations are compared detection by detection, and both are scored with P12's AP@0.5 evaluator.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rdqa.config import get_settings, load_params
from rdqa.metrics import evaluate_detections, map_summary
from rdqa.utils import read_json, write_json
from rdqa.vfm.data import image_path, load_rgb
from rdqa.vfm.dinodet import postprocess, preprocess
from rdqa.vfm.serve import OrtRunner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--client", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    s, p = get_settings(), load_params()
    v = p["vfm"]["det"]
    classes = p["classes"]
    refs = read_json(Path(s.data_dir) / "datasets" / "kitti_eval" / "eval_reference.json")
    client = read_json(args.client)
    node_preds = client["preds"]
    runner = OrtRunner(args.onnx, "cpu", args.threads)
    py_preds, n_same, max_box, max_score = {}, 0, 0.0, 0.0
    for f in sorted(node_preds):
        rgb = load_rgb(image_path(s.data_dir, f))
        x, sc = preprocess(rgb, runner.input_hw)
        heat, boxes = runner(x[None].astype(np.float32) / 255.0)
        py = postprocess(heat[0], boxes[0], classes, v["score_thr"], v["nms_iou"], v["max_det"], sc,
                         (rgb.shape[1], rgb.shape[0]))
        py_preds[f] = py
        nd = node_preds[f]
        if len(nd) == len(py) and [d["cls"] for d in nd] == [d["cls"] for d in py]:
            n_same += 1
            if nd:
                max_box = max(max_box, float(np.abs(np.array([d["box"] for d in nd]) -
                                                     np.array([d["box"] for d in py])).max()))
                max_score = max(max_score, float(np.abs(np.array([d["score"] for d in nd]) -
                                                        np.array([d["score"] for d in py])).max()))
    m_node = map_summary(evaluate_detections(node_preds, refs, classes))
    m_py = map_summary(evaluate_detections(py_preds, refs, classes))
    rtt = np.array(client["round_trip_ms"])
    out = {"onnx": args.onnx, "frames": len(node_preds), "score_threshold": v["score_thr"],
           "map50_cpp_node": m_node["map50"], "per_class_cpp_node": m_node["per_class"],
           "map50_python_onnxruntime": m_py["map50"],
           "frames_with_identical_detection_list": n_same,
           "max_abs_box_diff_px": round(max_box, 5), "max_abs_score_diff": round(max_score, 7),
           "round_trip_ms_p50": round(float(np.percentile(rtt, 50)), 2),
           "round_trip_ms_p95": round(float(np.percentile(rtt, 95)), 2),
           "round_trip_note": "publish sensor_msgs/Image (1242x375 rgb8) -> Detection2DArray received, same host",
           "node_stats": read_json(args.stats), "intra_op_threads": args.threads}
    write_json(args.out or (s.results_dir / "vfm" / "ros2" / "node_eval.json"), out)
    print(out)


if __name__ == "__main__":
    main()
