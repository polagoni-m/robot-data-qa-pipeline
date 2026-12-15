"""launch_testing: start detector_node with the tiny fixture model, publish an image, check the detections."""

import os
import time
import unittest

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import numpy as np
import pytest
import rclpy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


@pytest.mark.launch_test
def generate_test_description():
    node = launch_ros.actions.Node(
        package="rdqa_vfm_detector", executable="detector_node", name="vfm_detector",
        parameters=[{"model_path": os.path.join(FIX, "tiny_detector.onnx"), "score_threshold": 0.3,
                     "intra_op_threads": 1}],
        output="screen")
    return launch.LaunchDescription([node, launch_testing.actions.ReadyToTest()]), {"detector": node}


def expected_detections():
    rows = [line.split() for line in open(os.path.join(FIX, "dets.txt")) if line.strip()]
    return [(int(r[0]), float(r[1]), [float(v) for v in r[2:]]) for r in rows]


class TestDetectorNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def test_image_in_detections_out(self):
        node = rclpy.create_node("vfm_detector_test")
        received = []
        node.create_subscription(Detection2DArray, "detections", received.append, 10)
        pub = node.create_publisher(Image, "image", 10)
        img = np.fromfile(os.path.join(FIX, "image_20x50.rgb"), dtype=np.uint8)
        msg = Image(height=20, width=50, encoding="rgb8", step=150, data=img.tobytes())
        msg.header.frame_id = "camera"
        deadline = time.time() + 60.0
        next_pub = 0.0
        try:
            while time.time() < deadline and not received:
                if time.time() >= next_pub:
                    msg.header.stamp = node.get_clock().now().to_msg()
                    pub.publish(msg)
                    next_pub = time.time() + 0.5
                rclpy.spin_once(node, timeout_sec=0.1)
        finally:
            node.destroy_node()
        self.assertTrue(received, "no Detection2DArray received")
        out = received[0]
        self.assertEqual(out.header.frame_id, "camera")
        exp = expected_detections()
        self.assertEqual(len(out.detections), len(exp))
        names = ["car", "pedestrian", "cyclist"]
        for d, (cls, score, box) in zip(out.detections, exp):
            self.assertEqual(d.results[0].hypothesis.class_id, names[cls])
            self.assertAlmostEqual(d.results[0].hypothesis.score, score, places=4)
            self.assertAlmostEqual(d.bbox.center.position.x, 0.5 * (box[0] + box[2]), places=3)
            self.assertAlmostEqual(d.bbox.size_y, box[3] - box[1], places=3)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_code(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
