"""Unified Lab 410 Jetson camera reader (CSI GStreamer, USB V4L2, or ROS 2 /top_cam topic) + HSV YAML loader.

Matches the exact official week9/vision_common.py CSI GStreamer pipeline and 640x480 INTER_AREA geometry
so both OpenCV and vision_pose_best.pt (YOLO) receive the exact expected image framing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml


def build_csi_pipeline(
    sensor_id: int = 0,
    capture_width: int = 1920,
    capture_height: int = 1080,
    framerate: int = 30,
    flip_method: int = 0,
) -> str:
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        "video/x-raw(memory:NVMM), "
        f"width={capture_width}, height={capture_height}, "
        f"framerate={framerate}/1, format=NV12 ! "
        f"nvvidconv flip-method={flip_method} ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink max-buffers=1 drop=true sync=false"
    )


class TopCameraSource:
    """Unified camera interface returning resized BGR frames (width x height, default 640x480)."""

    def __init__(
        self,
        source: str = "csi",
        width: int = 640,
        height: int = 480,
        flip_method: int = 0,
        ros_node=None,
    ):
        self.source = str(source)
        self.width = int(width)
        self.height = int(height)
        self.flip_method = int(flip_method)
        self._cap: Optional[cv2.VideoCapture] = None
        self._ros_frame: Optional[np.ndarray] = None
        self._ros_sub = None
        self._is_ros_topic = self.source.startswith("/")

        if self._is_ros_topic:
            if ros_node is None:
                raise ValueError(f"ROS 2 node is required to subscribe to topic {self.source}")
            from cv_bridge import CvBridge
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Image

            self._bridge = CvBridge()

            def _on_img(msg: Image):
                self._ros_frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

            self._ros_sub = ros_node.create_subscription(Image, self.source, _on_img, qos_profile_sensor_data)
            return

        src_low = self.source.lower()
        if src_low == "csi" or src_low.startswith("csi:"):
            sensor_id = int(src_low.split(":")[1]) if ":" in src_low else 0
            pipe = build_csi_pipeline(sensor_id=sensor_id, flip_method=self.flip_method)
            self._cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
        elif self.source.isdigit():
            self._cap = cv2.VideoCapture(int(self.source))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            self._cap.set(cv2.CAP_PROP_FPS, 30)
        else:
            self._cap = cv2.VideoCapture(self.source)

        if self._cap is None or not self._cap.isOpened():
            if self._cap is not None:
                self._cap.release()
            raise RuntimeError(
                f"카메라를 열 수 없습니다: '{self.source}'.\n"
                "  - Jetson CSI 카메라: --camera csi (GStreamer OpenCV 필요, 다른 프로세스가 점유 중이면 종료)\n"
                "  - USB 웹캠: --camera 0 (또는 /dev/video0)\n"
                "  - 이미 실행 중인 ROS 2 토픽: --camera /top_cam"
            )

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if self._is_ros_topic:
            if self._ros_frame is None:
                return False, None
            frame = self._ros_frame.copy()
        else:
            assert self._cap is not None
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return False, None

        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def load_hsv_config(path: Optional[Path]) -> tuple[Optional[list[tuple[tuple[int, int, int], tuple[int, int, int]]]], float]:
    """Load HSV color ranges & min_area_px from YAML."""
    if path is None or not Path(path).exists():
        return None, 40.0
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw_ranges = cfg.get("hsv_ranges") or []
    ranges = [(tuple(int(v) for v in r["low"]), tuple(int(v) for v in r["high"])) for r in raw_ranges]
    min_area = float(cfg.get("min_area_px", 40.0))
    return (ranges if ranges else None), min_area


def save_hsv_config(path: Path, low: tuple[int, int, int], high: tuple[int, int, int], min_area_px: float = 40.0) -> None:
    data = {
        "hsv_ranges": [{"low": [int(x) for x in low], "high": [int(x) for x in high]}],
        "min_area_px": float(min_area_px),
    }
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
