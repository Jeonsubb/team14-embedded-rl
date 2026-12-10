"""Top-camera projection, checkerboard homography calibration, and OpenCV / YOLO-Hybrid cube XY detectors.

Shared between MuJoCo RGB evaluation (WSL) and real top-camera inference (Jetson).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraModel:
    K: np.ndarray        # (3, 3) intrinsics
    R_cw: np.ndarray     # (3, 3) world-to-camera rotation (columns = cam axes in world: R_wc = R_cw.T)
    origin: np.ndarray   # (3,) camera position in base_link

    @classmethod
    def from_mujoco(cls, model, data, camera_name: str = "top_view", width: int = 640, height: int = 480) -> "CameraModel":
        cam_id = model.camera(camera_name).id
        fovy = float(model.cam_fovy[cam_id])
        f = (height / 2.0) / np.tan(np.deg2rad(fovy) / 2.0)
        K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_wc = data.cam_xmat[cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        origin = data.cam_xpos[cam_id].copy()
        return cls(K=K, R_cw=R_wc.T, origin=origin)

    def project(self, pts_world: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(pts_world)
        cam = (pts - self.origin) @ self.R_cw.T
        uv = (cam @ self.K.T)
        uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1.0e-9)
        return uv[0] if pts_world.ndim == 1 else uv

    def pixel_to_plane_xy(self, uv: np.ndarray, plane_z: float) -> np.ndarray:
        """Intersect camera ray through pixel (u, v) with horizontal plane z = plane_z."""
        ray_cam = np.linalg.solve(self.K, np.array([uv[0], uv[1], 1.0], dtype=np.float64))
        ray_world = self.R_cw.T @ ray_cam
        t = (plane_z - self.origin[2]) / ray_world[2]
        hit = self.origin + t * ray_world
        return hit[:2]


class HomographyMapper:
    """Pixel (u, v) -> base_link (x, y) planar homography calibrated from checkerboard corners on Jetson."""

    def __init__(self, H: np.ndarray):
        self.H = np.asarray(H, dtype=np.float64).reshape(3, 3)

    @classmethod
    def fit(cls, pixels_uv: Sequence[Sequence[float]], world_xy_m: Sequence[Sequence[float]]) -> "HomographyMapper":
        src = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 1, 2)
        dst = np.asarray(world_xy_m, dtype=np.float64).reshape(-1, 1, 2)
        if len(src) < 4:
            raise ValueError("Need at least 4 point correspondences for homography")
        H, _ = cv2.findHomography(src, dst, method=0)
        if H is None:
            raise RuntimeError("cv2.findHomography failed")
        return cls(H)

    @classmethod
    def load(cls, path: Path) -> "HomographyMapper":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.array(data["H"], dtype=np.float64))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"H": self.H.tolist()}, indent=2), encoding="utf-8")

    def pixel_to_plane_xy(self, uv: np.ndarray, plane_z: float = 0.0) -> np.ndarray:
        p = np.array([float(uv[0]), float(uv[1]), 1.0], dtype=np.float64)
        w = self.H @ p
        return (w[:2] / max(float(w[2]), 1.0e-9)).astype(np.float64)


@dataclass(frozen=True)
class CubeDetection:
    xy_m: np.ndarray
    uv_px: np.ndarray
    valid: bool
    area_px: float
    confidence: float = 1.0


class OpenCVCubeDetector:
    """Fast HSV color-mask detector for a single assigned cube color (e.g. green in sim, assigned color on real)."""

    def __init__(
        self,
        camera: CameraModel | HomographyMapper,
        plane_z: float = 0.0,
        hsv_ranges: list[tuple[tuple[int, int, int], tuple[int, int, int]]] | None = None,
        min_area_px: float = 40.0,
        workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None = None,
    ):
        self.camera = camera
        self.plane_z = float(plane_z)
        # Default: green cube in pick_place_scene.xml
        self.hsv_ranges = hsv_ranges or [((35, 70, 50), (90, 255, 255))]
        self.min_area_px = float(min_area_px)
        self.workspace_xy = workspace_xy

    def detect(self, rgb: np.ndarray, roi_xyxy: tuple[int, int, int, int] | None = None) -> CubeDetection:
        x0 = y0 = 0
        crop = rgb
        if roi_xyxy is not None:
            h, w = rgb.shape[:2]
            x0 = max(0, int(roi_xyxy[0]))
            y0 = max(0, int(roi_xyxy[1]))
            x1 = min(w, int(roi_xyxy[2]))
            y1 = min(h, int(roi_xyxy[3]))
            if x1 <= x0 + 2 or y1 <= y0 + 2:
                return CubeDetection(np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64), False, 0.0, 0.0)
            crop = rgb[y0:y1, x0:x1]

        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in self.hsv_ranges:
            mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return CubeDetection(np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64), False, 0.0, 0.0)
        best = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(best))
        if area < self.min_area_px:
            return CubeDetection(np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64), False, area, 0.0)
        m = cv2.moments(best)
        if m["m00"] <= 1.0e-6:
            return CubeDetection(np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64), False, area, 0.0)
        uv = np.array([x0 + m["m10"] / m["m00"], y0 + m["m01"] / m["m00"]], dtype=np.float64)
        xy = self.camera.pixel_to_plane_xy(uv, self.plane_z)
        if self.workspace_xy is not None:
            (x_lo, x_hi), (y_lo, y_hi) = self.workspace_xy
            if not (x_lo <= xy[0] <= x_hi and y_lo <= xy[1] <= y_hi):
                return CubeDetection(xy, uv, False, area, 0.0)
        return CubeDetection(xy, uv, True, area, 1.0)


class YoloHybridCubeDetector:
    """Jetson real-world cube detector: YOLO (lighting/distractor robust) + optional OpenCV ROI centroid refinement."""

    def __init__(
        self,
        model_path: Path,
        camera: CameraModel | HomographyMapper,
        plane_z: float = 0.0,
        target_class: int = 0,
        conf_thres: float = 0.35,
        refine_hsv: OpenCVCubeDetector | None = None,
        workspace_xy: tuple[tuple[float, float], tuple[float, float]] = ((0.18, 0.46), (-0.16, 0.16)),
        imgsz: int = 640,
    ):
        from ultralytics import YOLO

        self.yolo = YOLO(str(model_path))
        self.camera = camera
        self.plane_z = float(plane_z)
        self.target_class = int(target_class)
        self.conf_thres = float(conf_thres)
        self.refine_hsv = refine_hsv
        self.workspace_xy = workspace_xy
        self.imgsz = int(imgsz)

    def detect(self, rgb: np.ndarray) -> CubeDetection:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        results = self.yolo.predict(bgr, imgsz=self.imgsz, conf=self.conf_thres, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return CubeDetection(np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64), False, 0.0, 0.0)

        boxes = results[0].boxes
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        xyxys = boxes.xyxy.cpu().numpy()

        best_det: CubeDetection | None = None
        for cid, conf, box in zip(cls_ids, confs, xyxys):
            if cid != self.target_class:
                continue
            x1, y1, x2, y2 = map(float, box)
            uv = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float64)
            area = max(0.0, (x2 - x1) * (y2 - y1))
            # Optional OpenCV centroid refinement inside the YOLO bounding box
            if self.refine_hsv is not None:
                sub = self.refine_hsv.detect(rgb, roi_xyxy=(int(x1), int(y1), int(x2), int(y2)))
                if sub.valid:
                    uv = sub.uv_px
            xy = self.camera.pixel_to_plane_xy(uv, self.plane_z)
            (x_lo, x_hi), (y_lo, y_hi) = self.workspace_xy
            if not (x_lo <= xy[0] <= x_hi and y_lo <= xy[1] <= y_hi):
                continue
            cand = CubeDetection(xy, uv, True, area, float(conf))
            if best_det is None or cand.confidence > best_det.confidence:
                best_det = cand

        if best_det is None:
            return CubeDetection(np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64), False, 0.0, 0.0)
        return best_det
