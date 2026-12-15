"""ros2 launch rdqa_vfm_detector detector.launch.py model_path:=/path/to/dinov2-lora-auto.onnx"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = [DeclareLaunchArgument("model_path"), DeclareLaunchArgument("score_threshold", default_value="0.3"),
            DeclareLaunchArgument("intra_op_threads", default_value="4"),
            DeclareLaunchArgument("image_topic", default_value="image"),
            DeclareLaunchArgument("stats_path", default_value="")]
    node = Node(package="rdqa_vfm_detector", executable="detector_node", name="vfm_detector",
                parameters=[{"model_path": LaunchConfiguration("model_path"),
                             "score_threshold": LaunchConfiguration("score_threshold"),
                             "intra_op_threads": LaunchConfiguration("intra_op_threads"),
                             "stats_path": LaunchConfiguration("stats_path")}],
                remappings=[("image", LaunchConfiguration("image_topic"))], output="screen")
    return LaunchDescription([*args, node])
