#!/usr/bin/env python3
"""/top_cam 이미지 → 큐브 위치 (base_link) 발행.   [Jetson에서 실행]

구독: /top_cam (sensor_msgs/Image, bgr8)
발행: /pick/cube_pose (geometry_msgs/Pose2D: x, y [m], theta = yaw [rad])  ← 큐브가 보일 때만
      /pick/debug_image (sensor_msgs/Image) 검출 결과 그림
"""

from __future__ import annotations

from pathlib import Path

from cv_bridge import CvBridge
from geometry_msgs.msg import Pose2D
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
import yaml

from .cube_detector import CubeDetector, PixelToBase, draw


class CubePoseNode(Node):
    def __init__(self) -> None:
        super().__init__("cube_pose_node")
        self.declare_parameter("config_path", str(Path("~/pick/real.yaml").expanduser()))
        path = Path(self.get_parameter("config_path").value).expanduser()
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.detector = CubeDetector(cfg["cube_detection"])
        self.converter = PixelToBase(cfg["calibration"])
        self.bridge = CvBridge()
        pose_cfg = cfg["cube_pose"]
        self.debug_every = int(pose_cfg["debug_every_n_frames"])
        self.count = 0
        self.pose_pub = self.create_publisher(Pose2D, pose_cfg["topic"], 10)
        self.debug_pub = self.create_publisher(Image, pose_cfg["debug_image_topic"], 2)
        self.create_subscription(Image, cfg["camera_topic"], self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f"config: {path} → {pose_cfg['topic']}")

    def on_image(self, msg: Image) -> None:
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        det = self.detector.detect(frame)
        if det is not None:
            self.converter.fill(det)
            pose = Pose2D()
            pose.x, pose.y, pose.theta = det.x, det.y, det.yaw
            self.pose_pub.publish(pose)
        self.count += 1
        if self.count % self.debug_every == 0:
            out = self.bridge.cv2_to_imgmsg(draw(frame, det), encoding="bgr8")
            out.header = msg.header
            self.debug_pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CubePoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
