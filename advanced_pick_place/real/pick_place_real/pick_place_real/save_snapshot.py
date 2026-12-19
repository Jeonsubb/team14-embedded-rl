#!/usr/bin/env python3
"""/top_cam 한 장을 PNG로 저장한다 (Homography 보정용).   [Jetson에서 실행]

ros2 run pick_place_real save_snapshot --ros-args -p output:=$HOME/pick/calib/snapshot.png
"""

from __future__ import annotations

from pathlib import Path

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class Snapshot(Node):
    def __init__(self) -> None:
        super().__init__("save_snapshot")
        self.declare_parameter("output", str(Path("~/pick/calib/snapshot.png").expanduser()))
        self.declare_parameter("topic", "/top_cam")
        self.output = Path(self.get_parameter("output").value).expanduser()
        self.bridge = CvBridge()
        self.done = False
        self.create_subscription(Image, self.get_parameter("topic").value, self.on_image, qos_profile_sensor_data)

    def on_image(self, msg: Image) -> None:
        if self.done:
            return
        self.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.output), self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8"))
        self.get_logger().info(f"saved {self.output}")
        self.done = True


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Snapshot()
    while rclpy.ok() and not node.done:
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
