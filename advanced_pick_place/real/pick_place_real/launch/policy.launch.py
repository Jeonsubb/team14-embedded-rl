"""[PC] 정책 실행 노드.

ros2 launch pick_place_real policy.launch.py config_path:=$HOME/pick/real.yaml \
    policy_path:=$HOME/pick/FINAL/policy_final.zip
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config_path", default_value=os.path.expanduser("~/pick/real.yaml")),
        DeclareLaunchArgument("policy_path", default_value=""),
        Node(package="pick_place_real", executable="policy_runner", output="screen",
             parameters=[{"config_path": LaunchConfiguration("config_path"),
                          "policy_path": LaunchConfiguration("policy_path")}]),
    ])
