#!/usr/bin/env python3
"""Step 3: Live Top-Camera & Cube Detector Preview + 10-second Interactive HSV Tuner.

Run BEFORE turning servo torque ON to verify:
  1. CSI / USB / ROS2 /top_cam image feed is crisp and unobstructed
  2. OpenCV / YOLO / Hybrid detects the cube reliably with steady center pixel (u, v)
  3. (Optional) --tune-hsv lets you adjust HSV sliders live for today's assigned cube color and press 's' to save!
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from camera_io import TopCameraSource, load_hsv_config, save_hsv_config
from vision import HomographyMapper, OpenCVCubeDetector, YoloHybridCubeDetector

KIT = Path(__file__).resolve().parent
GOAL_HALF_M = 0.025  # 시뮬 목표 영역 반폭 (models/manifest.json goal_half_width_m)


def goal_polygon_px(h_path: Path):
    """homography.json의 goal_center_robot_xy로 목표 영역(50 mm 정사각형)의 화면 꼭짓점과 중심 픽셀을 계산한다.
    jetson_runner와 같은 작업판 회전 보정(정책 좌표 기준 정사각형)을 쓴다."""
    import json
    h = json.loads(Path(h_path).read_text(encoding="utf-8"))
    if "goal_center_robot_xy" not in h:
        return None, None
    g = np.array(h["goal_center_robot_xy"], dtype=np.float64)
    try:
        from jetson_runner import PAN_AXIS_XY, _rot2, estimate_board_alignment
        alpha, _, n_pts = estimate_board_alignment(h)
        alpha = alpha if n_pts >= 3 else 0.0
    except Exception:
        PAN_AXIS_XY, alpha = np.zeros(2), 0.0
        _rot2 = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    to_v = lambda xy: PAN_AXIS_XY + _rot2(alpha) @ (xy - PAN_AXIS_XY)
    from_v = lambda xy: PAN_AXIS_XY + _rot2(-alpha) @ (xy - PAN_AXIS_XY)
    H_inv = np.linalg.inv(np.array(h["H"], dtype=np.float64))
    def px(xy):
        q = H_inv @ np.array([xy[0], xy[1], 1.0]); return q[:2] / q[2]
    gc = to_v(g)
    corners = [gc + GOAL_HALF_M * np.array([sx, sy]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return np.array([px(from_v(c)) for c in corners]).round().astype(np.int32), px(g)


def main() -> None:
    p = argparse.ArgumentParser(description="Live Top-Camera & Cube Detector Preview + HSV Tuner")
    p.add_argument("--camera", default="csi", help="'csi' (Lab 410 default), '0' (USB), or '/top_cam' (ROS2)")
    p.add_argument("--flip-method", type=int, default=2, help="CSI nvvidconv flip-method (0=none, 2=180deg; Lab 410 needs 2)")
    p.add_argument("--detector", choices=("opencv", "yolo", "hybrid"), default="opencv")
    p.add_argument("--hsv-config", type=Path, default=KIT / "config/hsv_default.yaml")
    p.add_argument("--tune-hsv", action="store_true", help="Open interactive HSV sliders and press 's' to save")
    p.add_argument("--save-hsv", type=Path, default=KIT / "config/hsv_active.yaml")
    p.add_argument("--yolo-model", type=Path, default=KIT / "models/vision_pose_best.pt")
    p.add_argument("--yolo-class", type=int, default=0, help="0=cube1, 1=cube2")
    p.add_argument("--yolo-conf", type=float, default=0.35)
    p.add_argument("--homography", type=Path, default=None, help="Optional homography.json to display live (x, y) mm")
    args = p.parse_args()

    ros_node = None
    if args.camera.startswith("/"):
        import rclpy
        rclpy.init()
        ros_node = rclpy.create_node("test_camera_and_detector")

    cam = TopCameraSource(args.camera, width=640, height=480, flip_method=args.flip_method, ros_node=ros_node)
    has_h = args.homography is not None and args.homography.exists()
    hmap = HomographyMapper.load(args.homography) if has_h else HomographyMapper(np.eye(3))
    goal_px, goal_c_px = goal_polygon_px(args.homography) if has_h else (None, None)
    if goal_px is not None:
        print(f"목표 영역 표시: 화면 중심 ({goal_c_px[0]:.0f}, {goal_c_px[1]:.0f}) px, 한 변 {2*GOAL_HALF_M*1000:.0f} mm (분홍 사각형)")

    hsv_ranges, min_area = load_hsv_config(args.hsv_config)
    ws_bounds = ((0.18, 0.46), (-0.16, 0.16)) if has_h else None
    opencv_det = OpenCVCubeDetector(hmap, plane_z=0.0, hsv_ranges=hsv_ranges, min_area_px=min_area, workspace_xy=ws_bounds)

    if args.detector == "opencv":
        detector = opencv_det
    elif args.detector == "yolo":
        detector = YoloHybridCubeDetector(
            args.yolo_model, hmap, plane_z=0.0, target_class=args.yolo_class, conf_thres=args.yolo_conf,
            workspace_xy=ws_bounds or ((-1e9, 1e9), (-1e9, 1e9)),
        )
    else:
        detector = YoloHybridCubeDetector(
            args.yolo_model, hmap, plane_z=0.0, target_class=args.yolo_class, conf_thres=args.yolo_conf,
            refine_hsv=opencv_det, workspace_xy=ws_bounds or ((-1e9, 1e9), (-1e9, 1e9)),
        )

    win = "Lab 410 Detector Preview (q/ESC: quit, s: save HSV)"
    cv2.namedWindow(win)
    if args.tune_hsv:
        init_low, init_high = (hsv_ranges[0] if hsv_ranges else ((35, 70, 50), (90, 255, 255)))
        for name, val, mx in [
            ("H_low", init_low[0], 179), ("H_high", init_high[0], 179),
            ("S_low", init_low[1], 255), ("S_high", init_high[1], 255),
            ("V_low", init_low[2], 255), ("V_high", init_high[2], 255),
        ]:
            cv2.createTrackbar(name, win, int(val), mx, lambda _x: None)

    print(f"Started preview | camera={args.camera} | detector={args.detector} | homography={'ON' if has_h else 'OFF'}")
    if args.tune_hsv:
        print(f"HSV 튜닝 모드 활성화: 슬라이더로 큐브만 하얗게 잡히도록 맞춘 뒤 's' 키를 눌러 {args.save_hsv}에 저장하세요.")

    t_prev = time.perf_counter()
    fps = 0.0
    try:
        while True:
            if ros_node is not None:
                import rclpy
                rclpy.spin_once(ros_node, timeout_sec=0.01)
            ok, bgr = cam.read()
            if not ok or bgr is None:
                cv2.waitKey(10)
                continue

            if args.tune_hsv:
                lo = (cv2.getTrackbarPos("H_low", win), cv2.getTrackbarPos("S_low", win), cv2.getTrackbarPos("V_low", win))
                hi = (cv2.getTrackbarPos("H_high", win), cv2.getTrackbarPos("S_high", win), cv2.getTrackbarPos("V_high", win))
                opencv_det.hsv_ranges = [(lo, hi)]

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            det = detector.detect(rgb)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now

            vis = bgr.copy()
            if goal_px is not None:
                cv2.polylines(vis, [goal_px.reshape(-1, 1, 2)], True, (255, 0, 255), 2)
                cv2.drawMarker(vis, (int(round(goal_c_px[0])), int(round(goal_c_px[1]))), (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
                cv2.putText(vis, "GOAL", (int(goal_px[:, 0].min()), int(goal_px[:, 1].min()) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            if det.valid:
                u, v = int(round(det.uv_px[0])), int(round(det.uv_px[1]))
                cv2.circle(vis, (u, v), 7, (0, 255, 0), 2)
                cv2.drawMarker(vis, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
                coord = f"xy=({det.xy_m[0]*1000:.1f}, {det.xy_m[1]*1000:+.1f})mm" if has_h else "no homography"
                txt = f"DETECTED | uv=({u},{v}) | {coord} | area={det.area_px:.0f} | conf={det.confidence:.2f}"
                col = (0, 255, 0)
            else:
                txt = "NOT DETECTED (adjust lighting / HSV / yolo-class)"
                col = (0, 80, 255)

            cv2.putText(vis, f"{args.detector.upper()} | {fps:4.1f} FPS | q:quit" + (" | s:save HSV" if args.tune_hsv else ""),
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(vis, txt, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

            if args.tune_hsv:
                hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                lo, hi = opencv_det.hsv_ranges[0]
                mask = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                cv2.putText(mask_bgr, f"HSV Mask low={lo} high={hi}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                vis = np.hstack([vis, mask_bgr])

            cv2.imshow(win, vis)
            key = cv2.waitKey(15) & 0xFF
            if key in (27, ord("q")):
                break
            if args.tune_hsv and key == ord("s"):
                lo, hi = opencv_det.hsv_ranges[0]
                save_hsv_config(args.save_hsv, lo, hi, min_area_px=min_area)
                print(f"[SAVED] HSV config -> {args.save_hsv} (low={lo}, high={hi})")
    finally:
        cam.release()
        cv2.destroyAllWindows()
        if ros_node is not None:
            import rclpy
            ros_node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
