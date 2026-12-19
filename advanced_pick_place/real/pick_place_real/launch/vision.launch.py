"""[Jetson] 탑 카메라 + 큐브 위치 노드.

ros2 launch pick_place_real vision.launch.py config_path:=$HOME/pick/real.yaml
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = LaunchConfiguration("config_path")
    return LaunchDescription([
        DeclareLaunchArgument("config_path", default_value=os.path.expanduser("~/pick/real.yaml")),
        Node(package="week07_vision_control", executable="top_camera_publisher", output="screen"),
        Node(package="pick_place_real", executable="cube_pose_node", output="screen",
             parameters=[{"config_path": config}]),
    ])
