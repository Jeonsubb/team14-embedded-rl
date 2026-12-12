#!/usr/bin/env python3
"""Step 4 (Recommended): 5-Point Cube-Touch Arm + Camera Hand-Eye Calibration for Lab 410 Jetson.

Simultaneously cancels:
  1. Top camera tilt, rotation, and off-center mounting
  2. 25mm cube-height perspective parallax
  3. OpenCV / YOLO centroid bias
  4. Physical robot base translation / yaw misalignment relative to checkerboard!

Saves homography.json containing H (pixel -> robot FK XY) AND goal_center_robot_xy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from camera_io import TopCameraSource, load_hsv_config
from kinematics import ArmKinematics
from vision import HomographyMapper, OpenCVCubeDetector, YoloHybridCubeDetector

KIT = Path(__file__).resolve().parent

POINT_LABELS = [
    "1/5: Red reference dot (start back-center)",
    "2/5: Left (+Y, 1 square left of red dot)",
    "3/5: Right (-Y, 1 square right of red dot)",
    "4/5: Start center (mid-front)",
    "5/5: GOAL SQUARE CENTER (saved as robot-frame goal_center!)",
]


def main() -> None:
    p = argparse.ArgumentParser(description="5-point Cube-Touch Arm+Camera Hand-Eye Calibration")
    p.add_argument("--camera", default="csi", help="'csi' (Lab 410 default), '0' (USB), or '/top_cam' (ROS2)")
    p.add_argument("--flip-method", type=int, default=2, help="CSI nvvidconv flip-method (Lab 410 top camera needs 2 = 180 deg)")
    p.add_argument("--detector", choices=("manual", "opencv", "yolo", "hybrid"), default="manual")
    p.add_argument("--hsv-config", type=Path, default=KIT / "config/hsv_default.yaml")
    p.add_argument("--yolo-model", type=Path, default=KIT / "models/vision_pose_best.pt")
    p.add_argument("--yolo-class", type=int, default=0)
    p.add_argument("--out", type=Path, default=KIT / "homography.json")
    args = p.parse_args()

    import rclpy
    from sensor_msgs.msg import JointState
    from std_srvs.srv import SetBool

    ctrl = yaml.safe_load((KIT / "config/control.yaml").read_text(encoding="utf-8"))
    joint_names = list(ctrl["joint_names"])
    kin = ArmKinematics(np.array(ctrl["joint_low_rad"]), np.array(ctrl["joint_high_rad"]))

    rclpy.init()
    node = rclpy.create_node("calibrate_arm_camera")
    latest_q: np.ndarray | None = None

    def _on_js(msg: JointState):
        nonlocal latest_q
        idx = {n: i for i, n in enumerate(msg.name)}
        if all(n in idx for n in joint_names):
            latest_q = np.array([msg.position[idx[n]] for n in joint_names], dtype=np.float64)

    node.create_subscription(JointState, "/real/joint_states", _on_js, 10)
    torque_cli = node.create_client(SetBool, "/robot/set_torque")
    if torque_cli.wait_for_service(timeout_sec=2.0):
        req = SetBool.Request()
        req.data = False
        fut = torque_cli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=2.0)
        print("[SAFETY] Servo torque DISABLED for safe hand-guiding.")

    print("Waiting for /real/joint_states (터미널 1에서 arm_io_node.py가 실행 중이어야 합니다) ...")
    while latest_q is None:
        rclpy.spin_once(node, timeout_sec=0.05)

    cam = TopCameraSource(
        args.camera,
        width=640,
        height=480,
        flip_method=args.flip_method,
        ros_node=node if args.camera.startswith("/") else None,
    )

    id_map = HomographyMapper(np.eye(3))
    hsv_ranges, min_area = load_hsv_config(args.hsv_config)
    opencv_det = OpenCVCubeDetector(id_map, 0.0, hsv_ranges=hsv_ranges, min_area_px=min_area)
    detector = None
    if args.detector == "opencv":
        detector = opencv_det
    elif args.detector == "yolo":
        detector = YoloHybridCubeDetector(args.yolo_model, id_map, 0.0, target_class=args.yolo_class, workspace_xy=((-1e9, 1e9), (-1e9, 1e9)))
    elif args.detector == "hybrid":
        detector = YoloHybridCubeDetector(
            args.yolo_model, id_map, 0.0, target_class=args.yolo_class, refine_hsv=opencv_det, workspace_xy=((-1e9, 1e9), (-1e9, 1e9))
        )

    clicked_uv: list[tuple[float, float]] = []

    def _on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked_uv.clear()
            clicked_uv.append((float(x), float(y)))

    win = "Step 4: 5-Point Cube-Touch Calibration"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, _on_click)

    pixels_uv: list[list[float]] = []
    robot_xy: list[list[float]] = []
    robot_z_mm: list[float] = []
    robot_pitch_deg: list[float] = []

    try:
        for label in POINT_LABELS:
            print(f"\n=== {label} ===")
            print("  [A] 로봇팔을 카메라 시야 밖으로 치운 뒤, 큐브 윗면 중앙을 클릭(또는 자동검출 확인)하고 'c' 키를 누르세요.")
            clicked_uv.clear()
            uv_pt = None
            while uv_pt is None:
                rclpy.spin_once(node, timeout_sec=0.01)
                ok, frame = cam.read()
                if not ok or frame is None:
                    cv2.waitKey(10)
                    continue
                vis = frame.copy()
                auto_uv = None
                if detector is not None:
                    det = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if det.valid:
                        auto_uv = (float(det.uv_px[0]), float(det.uv_px[1]))
                        cv2.circle(vis, (int(auto_uv[0]), int(auto_uv[1])), 7, (0, 255, 255), 2)
                if clicked_uv:
                    cv2.circle(vis, (int(clicked_uv[0][0]), int(clicked_uv[0][1])), 6, (0, 255, 0), -1)
                cv2.putText(vis, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
                cv2.putText(vis, "[Step A] Move arm away -> click cube center -> press 'c' (ESC abort)",
                            (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                cv2.imshow(win, vis)
                key = cv2.waitKey(20) & 0xFF
                if key == 27:
                    print("Calibration aborted by user.")
                    return
                if key == ord("c"):
                    if clicked_uv:
                        uv_pt = clicked_uv[0]
                    elif auto_uv is not None:
                        uv_pt = auto_uv

            print(f"  -> Recorded camera pixel uv = ({uv_pt[0]:.1f}, {uv_pt[1]:.1f})")
            print("  [B] 손으로 그리퍼 두 죠 끝이 작업판 바로 위를 스치도록 큐브 양옆에 맞춘 뒤 'r' 키를 누르세요.")
            fk_pt = None
            rec_z = 0.0
            rec_pitch = 0.0
            while fk_pt is None:
                rclpy.spin_once(node, timeout_sec=0.01)
                ok, frame = cam.read()
                pinch_xyz, ee_app, _, _ = kin.fk(latest_q[:5])
                z_mm = float(pinch_xyz[2] * 1000.0)
                pitch_deg = float(np.rad2deg(np.arcsin(np.clip(-ee_app[2], -1.0, 1.0))))
                if ok and frame is not None:
                    vis = frame.copy()
                    cv2.putText(vis, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
                    cv2.putText(
                        vis,
                        f"FK=({pinch_xyz[0]*1000:.1f},{pinch_xyz[1]*1000:+.1f})mm | Z={z_mm:+.1f}mm | pitch={pitch_deg:.1f}deg | roll={latest_q[4]:+.2f}",
                        (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 2,
                    )
                    if robot_z_mm:
                        z_ref = float(np.mean(robot_z_mm))
                        dz = z_mm - z_ref
                        col_z = (0, 255, 0) if abs(dz) <= 3.0 else (0, 140, 255)
                        hint = f"Z consistency: ref={z_ref:+.1f}mm, delta={dz:+.1f}mm (keep |delta|<=3mm) -> press 'r'"
                    else:
                        col_z = (255, 255, 255)
                        hint = "[Step B] Match jaw tips to cube bottom edge (typical Z~9..14mm, pitch~40..50deg) -> 'r'"
                    cv2.putText(vis, hint, (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col_z, 1)
                    cv2.imshow(win, vis)
                key = cv2.waitKey(20) & 0xFF
                if key == 27:
                    print("Calibration aborted by user.")
                    return
                if key == ord("r"):
                    fk_pt = [float(pinch_xyz[0]), float(pinch_xyz[1])]
                    rec_z = z_mm
                    rec_pitch = pitch_deg

            print(
                f"  -> Recorded robot FK xy = ({fk_pt[0]*1000:.1f}, {fk_pt[1]*1000:+.1f}) mm "
                f"| Z = {rec_z:+.1f} mm | pitch = {rec_pitch:.1f} deg"
            )
            pixels_uv.append([uv_pt[0], uv_pt[1]])
            robot_xy.append(fk_pt)
            robot_z_mm.append(rec_z)
            robot_pitch_deg.append(rec_pitch)
    finally:
        cam.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

    src = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 1, 2)
    dst = np.asarray(robot_xy, dtype=np.float64).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, method=cv2.RANSAC)
    if H is None:
        H, _ = cv2.findHomography(src, dst, method=0)
    hmap = HomographyMapper(H)
    errs = [
        float(np.linalg.norm(hmap.pixel_to_plane_xy(np.array(u), 0.0) - np.array(w)) * 1000.0)
        for u, w in zip(pixels_uv, robot_xy)
    ]
    goal_center_robot_xy = robot_xy[-1]
    z_spread = float(np.max(robot_z_mm) - np.min(robot_z_mm))
    p_spread = float(np.max(robot_pitch_deg) - np.min(robot_pitch_deg))
    out_data = {
        "H": H.tolist(),
        "goal_center_robot_xy": goal_center_robot_xy,
        "calibration_points_uv": pixels_uv,
        "calibration_points_robot_xy": robot_xy,
        "calibration_points_z_mm": [round(v, 2) for v in robot_z_mm],
        "calibration_points_pitch_deg": [round(v, 1) for v in robot_pitch_deg],
        "reprojection_errors_mm": [round(e, 3) for e in errs],
    }
    args.out.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    max_err = float(np.max(errs))
    mean_err = float(np.mean(errs))
    print("\n" + "=" * 72)
    print(f"Saved {args.out}")
    print(f"  goal_center_robot_xy = ({goal_center_robot_xy[0]*1000:.1f}, {goal_center_robot_xy[1]*1000:+.1f}) mm")
    print(f"  Reprojection error   = mean {mean_err:.2f} mm, max {max_err:.2f} mm")
    print(
        f"  Touch consistency    = Z [{min(robot_z_mm):+.1f} .. {max(robot_z_mm):+.1f}] mm (spread {z_spread:.1f} mm) | "
        f"pitch [{min(robot_pitch_deg):.1f} .. {max(robot_pitch_deg):.1f}] deg (spread {p_spread:.1f} deg)"
    )
    if max_err <= 3.5 and z_spread <= 5.0:
        print("  [PASS] 캘리브레이션 정밀도 및 5점 깊이 일관성 우수! Step 5 (드라이런)로 진행하세요.")
    else:
        if max_err > 3.5:
            print("  [WARN] 재투영 오차가 3.5 mm를 초과했습니다. 클릭/터치 시 큐브가 밀리지 않았는지 확인 후 재보정을 권장합니다.")
        if z_spread > 5.0:
            print("  [WARN] 5개 지점의 터치 깊이(Z) 편차가 5.0 mm를 초과했습니다. 5곳 모두 같은 깊이로 재보정하세요.")
    if np.mean(robot_z_mm) < -6.0 or np.mean(robot_z_mm) > 15.0:
        print("  [WARN] 평균 FK Z 값이 정상 범위(Lab 410 영점 보정 후 약 0~10 mm)에서 크게 벗어났습니다. "
              "arm_io_node.py를 config/joints.yaml(zero_offset_rad 보정값 포함)로 다시 실행했는지 점검하세요.")
    print("=" * 72)


if __name__ == "__main__":
    main()
