"""큐브 색 검출 + 픽셀 → base_link 좌표 변환. ROS 없이 OpenCV/numpy만 사용.

1) HSV 색 범위로 마스크 → 가장 큰 덩어리 → minAreaRect (중심, 각도)
2) Homography(작업판 평면 픽셀 → base_link XY)
3) 높이 시차 보정 + 잔여 오프셋
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml


def fold_yaw_90(yaw: float) -> float:
    return (yaw + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0


@dataclass
class CubeDetection:
    u: float
    v: float
    angle_px_rad: float
    area: float
    box: np.ndarray            # (4, 2) 픽셀 꼭짓점
    x: float = 0.0             # base_link (m)
    y: float = 0.0
    yaw: float = 0.0           # base_link, 90도 접기 후


class CubeDetector:
    def __init__(self, cfg: dict) -> None:
        self.ranges = [(np.array(r["lower"], np.uint8), np.array(r["upper"], np.uint8)) for r in cfg["hsv_ranges"]]
        self.min_area = float(cfg["min_area_px"])
        self.max_area = float(cfg["max_area_px"])
        k = int(cfg["morphology_kernel"])
        self.kernel = np.ones((k, k), np.uint8)
        self.roi = [int(v) for v in cfg["roi"]]

    def mask(self, bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.ranges:
            mask |= cv2.inRange(hsv, lo, hi)
        u0, v0, u1, v1 = self.roi
        roi = np.zeros_like(mask)
        roi[v0:v1, u0:u1] = 255
        mask &= roi
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

    def detect(self, bgr: np.ndarray) -> Optional[CubeDetection]:
        contours, _ = cv2.findContours(self.mask(bgr), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in contours:
            area = cv2.contourArea(c)
            if self.min_area <= area <= self.max_area and (best is None or area > best[0]):
                best = (area, c)
        if best is None:
            return None
        area, contour = best
        rect = cv2.minAreaRect(contour)
        (u, v), _, angle_deg = rect
        return CubeDetection(float(u), float(v), math.radians(angle_deg), float(area), cv2.boxPoints(rect))


class PixelToBase:
    def __init__(self, cfg: dict) -> None:
        path = Path(cfg["homography_path"]).expanduser()
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.H = np.asarray(data["homography"], dtype=np.float64).reshape(3, 3)
        self.nadir = np.asarray(cfg["camera_nadir_xy"], dtype=np.float64)
        self.ratio = 1.0 - float(cfg["parallax_height_m"]) / float(cfg["camera_height_m"])
        self.offset = np.asarray(cfg["offset_xy_m"], dtype=np.float64)

    def plane(self, u: float, v: float) -> np.ndarray:
        p = self.H @ np.array([u, v, 1.0])
        return p[:2] / p[2]

    def to_base(self, u: float, v: float) -> np.ndarray:
        xy = self.plane(u, v)
        return self.nadir + (xy - self.nadir) * self.ratio + self.offset

    def fill(self, det: CubeDetection) -> CubeDetection:
        xy = self.to_base(det.u, det.v)
        det.x, det.y = float(xy[0]), float(xy[1])
        # 이미지 각도를 base 각도로: 중심에서 그 방향으로 10 px 떨어진 점을 함께 변환
        du, dv = 10.0 * math.cos(det.angle_px_rad), 10.0 * math.sin(det.angle_px_rad)
        p0, p1 = self.plane(det.u, det.v), self.plane(det.u + du, det.v + dv)
        det.yaw = fold_yaw_90(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
        return det


def draw(bgr: np.ndarray, det: Optional[CubeDetection]) -> np.ndarray:
    img = bgr.copy()
    if det is None:
        cv2.putText(img, "cube: not found", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return img
    cv2.drawContours(img, [det.box.astype(np.int32)], 0, (0, 255, 255), 2)
    cv2.circle(img, (int(det.u), int(det.v)), 3, (0, 0, 255), -1)
    cv2.putText(img, f"x={det.x:.3f} y={det.y:+.3f} yaw={math.degrees(det.yaw):+.0f}deg",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return img
