#!/usr/bin/env python3
"""Step 4 (Quick Fallback): 4-Point Checkerboard Homography Calibration (CSI / USB / ROS2 /top_cam).

Click 4 known intersections on the 60x60 mm checkerboard relative to the red reference dot (0.270, 0.000):
  1. Red dot:              (0.270,  0.000)
  2. Left 1 square (+Y):   (0.270,  0.060)
  3. Right 1 square (-Y):  (0.270, -0.060)
  4. Goal center (2 up):   (0.390,  0.000)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from camera_io import TopCameraSource
from vision import HomographyMapper

KIT = Path(__file__).resolve().parent

WORLD_POINTS = [
    (0.270,  0.000),
    (0.270,  0.060),
    (0.270, -0.060),
    (0.390,  0.000),
]


def main() -> None:
    p = argparse.ArgumentParser(description="4-point Checkerboard Homography Calibration")
    p.add_argument("--camera", default="csi", help="'csi' (Lab 410 default), '0' (USB), or '/top_cam' (ROS2)")
    p.add_argument("--flip-method", type=int, default=2, help="CSI nvvidconv flip-method (Lab 410 top camera needs 2 = 180 deg)")
    p.add_argument("--out", type=Path, default=KIT / "homography.json")
    args = p.parse_args()

    ros_node = None
    if args.camera.startswith("/"):
        import rclpy
        rclpy.init()
        ros_node = rclpy.create_node("calibrate_homography")

    cam = TopCameraSource(args.camera, width=640, height=480, flip_method=args.flip_method, ros_node=ros_node)
    frame = None
    try:
        for _ in range(60):
            if ros_node is not None:
                import rclpy
                rclpy.spin_once(ros_node, timeout_sec=0.05)
            ok, f = cam.read()
            if ok and f is not None:
                frame = f
                if _ >= 5:
                    break
    finally:
        cam.release()
        if ros_node is not None:
            import rclpy
            ros_node.destroy_node()
            rclpy.shutdown()

    if frame is None:
        raise RuntimeError("카메라에서 프레임을 읽지 못했습니다.")

    clicks: list[tuple[int, int]] = []

    def _on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(WORLD_POINTS):
            clicks.append((x, y))
            print(f"Clicked #{len(clicks)} -> pixel=({x}, {y}) for world={WORLD_POINTS[len(clicks)-1]}")

    win = "4-Point Checkerboard Calibration (ESC abort)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, _on_click)
    while len(clicks) < len(WORLD_POINTS):
        vis = frame.copy()
        wx, wy = WORLD_POINTS[len(clicks)]
        cv2.putText(vis, f"Click point {len(clicks)+1}/4: ({wx:.3f}, {wy:+.3f}) m", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        for i, (cx, cy) in enumerate(clicks):
            cv2.circle(vis, (cx, cy), 5, (0, 255, 0), -1)
            cv2.putText(vis, str(i + 1), (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(win, vis)
        if cv2.waitKey(30) & 0xFF == 27:
            cv2.destroyAllWindows()
            return
    cv2.destroyAllWindows()

    hmap = HomographyMapper.fit(clicks, WORLD_POINTS)
    hmap.save(args.out)
    errs = [np.linalg.norm(hmap.pixel_to_plane_xy(np.array(u), 0.0) - np.array(w)) * 1000.0 for u, w in zip(clicks, WORLD_POINTS)]
    print(f"Saved {args.out} | max calibration error = {max(errs):.2f} mm")


if __name__ == "__main__":
    main()
