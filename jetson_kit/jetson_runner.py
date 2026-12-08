#!/usr/bin/env python3
"""Step 5 & 6: Standalone Lab 410 Jetson V4 48D Pure-NumPy RL Policy Runner.

Features:
  - Pure-NumPy 48D Actor inference (~0.5 ms/step, zero PyTorch/MuJoCo/SB3 dependency!)
  - Exact official robot.xml 6-joint jaw_pads FK (0.00 um) & 5-DOF IK
  - 3-layer hardware joint safety clamp (solve_ik + final np.clip before publish + arm_io_node.py)
  - Supports CSI GStreamer (--camera csi), USB (--camera 0), or ROS 2 topic (--camera /top_cam)
  - Supports OpenCV (--detector opencv), YOLO (--detector yolo), and Hybrid (--detector hybrid)
  - Automatic calibrated goal_center_robot_xy loading from homography.json
  - Torque-OFF safety --dry-run mode (full camera + RL inference without publishing /joint_targets)
  - Automatic annotated video (logs/trial_*.mp4) & CSV telemetry (logs/trial_*.csv) recording!
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import signal
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from camera_io import TopCameraSource, load_hsv_config
from kinematics import ArmKinematics
from vision import HomographyMapper, OpenCVCubeDetector, YoloHybridCubeDetector

KIT = Path(__file__).resolve().parent
GRIP_LOW_RAD = 0.04
GRIP_HIGH_RAD = 0.68
# Lab 410 wrist camera cable: the real wrist_roll must stay in this range (negative roll winds the cable).
REAL_SAFE_ROLL_RAD = (0.05, 2.90)


class NumpyPolicy:
    def __init__(self, path: Path):
        d = np.load(path, allow_pickle=False)
        n = int(d["num_layers"])
        self.act = str(d["activation"])
        self.squash = bool(int(d["squash"]))
        self.layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(n)]

    def predict(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for i, (W, b) in enumerate(self.layers):
            x = x @ W.T + b
            if i < len(self.layers) - 1:
                x = np.tanh(x) if self.act == "tanh" else np.maximum(0.0, x)
        if self.squash:
            x = np.tanh(x)
        return np.clip(x, -1.0, 1.0)


class PolicyController:
    """Pure-NumPy V4 48D observation builder + Actor MLP + 5-DOF IK + velocity-limited safety clamp."""

    def __init__(self, kit_dir: Path = KIT):
        self.kit_dir = Path(kit_dir)
        # Support both flat (jetson_kit/) and structured (config/, models/) kit layouts
        ctrl_path = self.kit_dir / "config/control.yaml"
        if not ctrl_path.exists():
            ctrl_path = self.kit_dir / "control.yaml"
        man_path = self.kit_dir / "models/manifest.json"
        if not man_path.exists():
            man_path = self.kit_dir / "manifest.json"
        w_path = self.kit_dir / "models/actor_weights.npz"
        if not w_path.exists():
            w_path = self.kit_dir / "actor_weights.npz"

        self.ctrl = yaml.safe_load(ctrl_path.read_text(encoding="utf-8"))
        self.manifest = json.loads(man_path.read_text(encoding="utf-8"))
        self.policy = NumpyPolicy(w_path)

        self.action_mode = self.manifest["action_mode"]
        self.joint_names = list(self.ctrl["joint_names"])
        self.q_low = np.array(self.ctrl["joint_low_rad"], dtype=np.float64)
        self.q_high = np.array(self.ctrl["joint_high_rad"], dtype=np.float64)
        self.max_vel = np.array(self.ctrl["max_velocity_rad_s"], dtype=np.float64)
        # Real encoder reading = simulation angle + real_minus_sim_rad (Lab 410: gripper +0.15 rad)
        self.real_minus_sim = np.array(self.ctrl.get("real_minus_sim_rad", [0.0] * 6), dtype=np.float64)
        if not (REAL_SAFE_ROLL_RAD[0] <= self.q_low[4] + self.real_minus_sim[4] and self.q_high[4] + self.real_minus_sim[4] <= REAL_SAFE_ROLL_RAD[1]):
            raise ValueError(f"control.yaml wrist_roll limits [{self.q_low[4]}, {self.q_high[4]}] leave the cable-safe range {REAL_SAFE_ROLL_RAD}")
        self.hz = float(self.ctrl["policy_hz"])
        self.kin = ArmKinematics(self.q_low, self.q_high)
        self.goal_center = np.array(self.manifest["goal_center_m"], dtype=np.float64)
        self.goal_half_width = np.array(self.manifest.get("goal_half_width_m", [0.025, 0.025]), dtype=np.float64)
        self.ee_ws_low = np.array(self.ctrl["ee_ws_low"], dtype=np.float64)
        self.ee_ws_high = np.array(self.ctrl["ee_ws_high"], dtype=np.float64)
        self.xy_center = 0.5 * (self.ee_ws_low[:2] + self.ee_ws_high[:2])
        self.xy_half = 0.5 * (self.ee_ws_high[:2] - self.ee_ws_low[:2])
        self.ee_delta_xyz = np.array(self.ctrl["ee_delta_xyz_m"], dtype=np.float64)
        self.ee_delta_pitch = float(self.ctrl["ee_delta_pitch_rad"])
        self.ee_pitch_low = float(self.ctrl["ee_pitch_low_rad"])
        self.ee_pitch_high = float(self.ctrl["ee_pitch_high_rad"])
        self.ee_max_lead = float(self.ctrl["ee_max_lead_m"])
        self.joint_delta = np.array(self.ctrl["joint_delta_rad"], dtype=np.float64)
        self.joint_max_lead = float(self.ctrl["joint_max_lead_rad"])
        self.act_dim = 5 if self.action_mode == "ee_delta" else 6
        self.reset_state(np.array(self.ctrl["ready_rad"], dtype=np.float64))

    def reset_state(self, q_init: np.ndarray) -> None:
        self.q_target = np.clip(np.asarray(q_init, dtype=np.float64).copy(), self.q_low, self.q_high)
        self.q_cmd = self.q_target.copy()
        ee_xyz, ee_app, _, _ = self.kin.fk(self.q_target[:5])
        self.ee_cmd = ee_xyz.copy()
        self.pitch_cmd = float(np.clip(np.arcsin(np.clip(-ee_app[2], -1.0, 1.0)), self.ee_pitch_low, self.ee_pitch_high))
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)

    def build_obs(self, q: np.ndarray, qd: np.ndarray, cube_xy: np.ndarray) -> np.ndarray:
        q_norm = 2.0 * (q - self.q_low) / (self.q_high - self.q_low) - 1.0
        qd_norm = np.clip(qd / np.maximum(self.max_vel, 0.1), -3.0, 3.0)
        q_err_norm = np.clip((self.q_target - q) / 0.15, -2.0, 2.0)
        ee_xyz, ee_app, ee_cls, _ = self.kin.fk(q[:5])
        ee_tgt_xyz, _, _, _ = self.kin.fk(self.q_target[:5])
        ee_norm = 2.0 * (ee_xyz - self.ee_ws_low) / (self.ee_ws_high - self.ee_ws_low) - 1.0
        ee_err_norm = np.clip((ee_tgt_xyz - ee_xyz) / 0.03, -2.0, 2.0)
        _, _, gap_mid_xyz, _ = self.kin.jaw_pads(q)
        cube_xy_norm = (cube_xy - self.xy_center) / self.xy_half
        cube_rel_ee_xy = (cube_xy - ee_xyz[:2]) / 0.15
        cube_rel_gap_xy = (cube_xy - gap_mid_xyz[:2]) / 0.15
        goal_rel_ee_xyz = (self.goal_center - ee_xyz) / 0.20
        goal_rel_cube_xy = (self.goal_center[:2] - cube_xy) / 0.20
        w_g = float(np.min(self.goal_half_width))
        cube_goal_prox = np.array([np.exp(-float(np.linalg.norm(self.goal_center[:2] - cube_xy)) / w_g)], dtype=np.float64)
        raw_margin = float(np.min(self.goal_half_width - np.abs(cube_xy - self.goal_center[:2])))
        cube_goal_margin = np.array([np.clip(raw_margin / w_g, -2.0, 1.0)], dtype=np.float64)
        obs = np.concatenate([
            q_norm, qd_norm, q_err_norm, ee_norm, ee_app, ee_cls, ee_err_norm,
            cube_xy_norm, cube_rel_ee_xy, cube_rel_gap_xy, goal_rel_ee_xyz, goal_rel_cube_xy,
            cube_goal_prox, cube_goal_margin, self.prev_action,
        ]).astype(np.float32)
        return np.clip(obs, -5.0, 5.0)

    def step(self, q: np.ndarray, qd: np.ndarray, cube_xy: np.ndarray, dt: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        obs = self.build_obs(q, qd, cube_xy)
        act = self.policy.predict(obs).astype(np.float64)
        grip_target = float(GRIP_LOW_RAD + 0.5 * (act[-1] + 1.0) * (GRIP_HIGH_RAD - GRIP_LOW_RAD))
        if self.action_mode == "ee_delta":
            ee_act, _, _, _ = self.kin.fk(q[:5])
            self.ee_cmd = np.clip(self.ee_cmd, ee_act - self.ee_max_lead, ee_act + self.ee_max_lead)
            self.ee_cmd = np.clip(self.ee_cmd + act[:3] * self.ee_delta_xyz, self.ee_ws_low, self.ee_ws_high)
            self.pitch_cmd = float(np.clip(self.pitch_cmd + act[3] * self.ee_delta_pitch, self.ee_pitch_low, self.ee_pitch_high))
            q5_target, _ = self.kin.solve_ik(self.ee_cmd, self.pitch_cmd, q[:5], max_iters=10)
            self.q_target = np.clip(np.r_[q5_target, grip_target], self.q_low, self.q_high)
        else:
            q_base = np.clip(self.q_target[:5], q[:5] - self.joint_max_lead, q[:5] + self.joint_max_lead)
            q5_target = np.clip(q_base + act[:5] * self.joint_delta[:5], self.q_low[:5], self.q_high[:5])
            self.q_target = np.clip(np.r_[q5_target, grip_target], self.q_low, self.q_high)
        step_dt = (1.0 / self.hz) if dt is None else float(dt)
        max_delta = self.max_vel * step_dt
        # Explicit final hardware safety clamp (3rd layer alongside solve_ik and arm_io_node.py!)
        self.q_cmd = np.clip(self.q_cmd + np.clip(self.q_target - self.q_cmd, -max_delta, max_delta), self.q_low, self.q_high)
        self.prev_action = act.copy()
        return self.q_cmd.copy(), act


def run_ros2_live(args, ctrl: PolicyController, dry_run: bool = False) -> None:
    """Live 20 Hz closed-loop ROS 2 node matching week10/arm_io.py topics."""
    import rclpy
    from sensor_msgs.msg import JointState

    if not args.homography.exists():
        raise FileNotFoundError(
            f"호모그래피 파일이 없습니다: {args.homography}\n"
            "먼저 Step 4 (calibrate_arm_camera.py 또는 calibrate_homography.py)를 실행해 homography.json을 생성하세요."
        )

    hmap = HomographyMapper.load(args.homography)
    h_raw = json.loads(Path(args.homography).read_text(encoding="utf-8"))
    if "goal_center_robot_xy" in h_raw:
        ctrl.goal_center[:2] = np.array(h_raw["goal_center_robot_xy"], dtype=np.float64)
        print(f"[CALIB] Loaded robot-frame goal_center_xy = ({ctrl.goal_center[0]*1000:.1f}, {ctrl.goal_center[1]*1000:+.1f}) mm")
    else:
        print(f"[CALIB] Using default goal_center_xy = ({ctrl.goal_center[0]*1000:.1f}, {ctrl.goal_center[1]*1000:+.1f}) mm")

    hsv_ranges, min_area = load_hsv_config(args.hsv_config)
    ws_bounds = ((0.18, 0.46), (-0.16, 0.16))
    opencv_det = OpenCVCubeDetector(hmap, plane_z=0.0, hsv_ranges=hsv_ranges, min_area_px=min_area, workspace_xy=ws_bounds)
    if args.detector == "opencv":
        detector = opencv_det
    elif args.detector == "yolo":
        detector = YoloHybridCubeDetector(args.yolo_model, hmap, plane_z=0.0, target_class=args.yolo_class, conf_thres=args.yolo_conf, workspace_xy=ws_bounds)
    else:
        detector = YoloHybridCubeDetector(args.yolo_model, hmap, plane_z=0.0, target_class=args.yolo_class, conf_thres=args.yolo_conf, refine_hsv=opencv_det, workspace_xy=ws_bounds)

    rclpy.init()
    node = rclpy.create_node("so101_rl_v4_runner")
    cam = TopCameraSource(
        args.camera,
        width=640,
        height=480,
        flip_method=args.flip_method,
        ros_node=node if args.camera.startswith("/") else None,
    )

    latest_q: np.ndarray | None = None
    latest_qd = np.zeros(6, dtype=np.float64)
    last_q_time: float | None = None

    def _on_js(msg: JointState):
        nonlocal latest_q, latest_qd, last_q_time
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(n in idx for n in ctrl.joint_names):
            return
        # Convert real encoder readings into the simulation joint convention used by the policy
        q_now = np.array([msg.position[idx[n]] for n in ctrl.joint_names], dtype=np.float64) - ctrl.real_minus_sim
        now = time.monotonic()
        if msg.velocity and len(msg.velocity) == len(msg.name):
            latest_qd = np.array([msg.velocity[idx[n]] for n in ctrl.joint_names], dtype=np.float64)
        elif latest_q is not None and last_q_time is not None and now - last_q_time > 1e-4:
            latest_qd = (q_now - latest_q) / (now - last_q_time)
        latest_q = q_now
        last_q_time = now

    node.create_subscription(JointState, "/real/joint_states", _on_js, 10)
    pub = None if dry_run else node.create_publisher(JointState, "/joint_targets", 10)

    def _publish(q_cmd: np.ndarray):
        if pub is None:
            return
        safe_q = np.clip(q_cmd, ctrl.q_low, ctrl.q_high) + ctrl.real_minus_sim
        if not (REAL_SAFE_ROLL_RAD[0] <= safe_q[4] <= REAL_SAFE_ROLL_RAD[1]):
            print(f"[SAFETY] wrist_roll {safe_q[4]:+.3f} rad outside cable-safe range {REAL_SAFE_ROLL_RAD}; command NOT sent")
            return
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = ctrl.joint_names
        msg.position = [float(v) for v in safe_q]
        pub.publish(msg)

    stop_flag = False

    def _sig(_s, _f):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _sig)

    print("Waiting for /real/joint_states (터미널 1에서 arm_io_node.py가 실행 중이어야 합니다) ...")
    while not stop_flag and latest_q is None:
        rclpy.spin_once(node, timeout_sec=0.05)
    if stop_flag or latest_q is None:
        cam.release(); node.destroy_node(); rclpy.shutdown(); return
    roll_real = float(latest_q[4] + ctrl.real_minus_sim[4])
    if not (REAL_SAFE_ROLL_RAD[0] - 0.05 <= roll_real <= REAL_SAFE_ROLL_RAD[1] + 0.05):
        print(f"[ABORT] 현재 wrist_roll={roll_real:+.3f} rad가 카메라 선 안전 구간 {REAL_SAFE_ROLL_RAD} 밖입니다. "
              "토크 OFF 상태에서 손으로 손목을 양수 구간(약 +1.6 rad, 두 턱 수평)으로 돌려 놓고 다시 실행하세요.")
        cam.release(); node.destroy_node(); rclpy.shutdown(); return

    if not dry_run:
        ready_q = np.array(ctrl.ctrl["ready_rad"], dtype=np.float64)
        q_cur = latest_q.copy()
        print("[READY] Smoothly moving arm to open ready pose (~3s) ...")
        for _ in range(70):
            if stop_flag:
                break
            q_cur = np.clip(q_cur + np.clip(ready_q - q_cur, -ctrl.max_vel * 0.05, ctrl.max_vel * 0.05), ctrl.q_low, ctrl.q_high)
            _publish(q_cur)
            rclpy.spin_once(node, timeout_sec=0.05)
            time.sleep(0.05)
        if not args.auto_start and not stop_flag:
            input("\n[확인] 큐브를 작업 영역에 놓고, 토크가 ON인지 확인한 뒤 Enter를 누르면 30초 RL 추론을 시작합니다 (중단: Ctrl+C) ...")
    else:
        print("\n[DRY-RUN] 토크 OFF 안전 점검 모드 (/joint_targets를 발행하지 않고 추론만 10초간 확인합니다) ...")

    ctrl.reset_state(latest_q.copy())
    last_valid_xy: np.ndarray | None = None
    dt = 1.0 / ctrl.hz
    run_dur = min(args.duration, 10.0) if dry_run else args.duration

    # Optional trial logger (video MP4 + CSV telemetry)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = KIT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = "dryrun" if dry_run else "trial"
    csv_path = log_dir / f"{tag}_{ts}.csv"
    mp4_path = log_dir / f"{tag}_{ts}.mp4"
    csv_file = csv_path.open("w", newline="", encoding="utf-8") if not args.no_record else None
    csv_writer = csv.writer(csv_file) if csv_file is not None else None
    if csv_writer is not None:
        csv_writer.writerow(["t_s", "det_valid", "cube_x_mm", "cube_y_mm", "ee_x_mm", "ee_y_mm", "ee_z_mm",
                             "q0", "q1", "q2", "q3", "q4", "q5", "cmd0", "cmd1", "cmd2", "cmd3", "cmd4", "cmd5", "loop_ms"])
    vid_writer = None
    if not args.no_record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vid_writer = cv2.VideoWriter(str(mp4_path), fourcc, ctrl.hz, (640, 480))

    print(f"[START] V4 48D RL loop ({'DRY-RUN' if dry_run else 'LIVE ROS2'} | 20 Hz | {run_dur:.1f}s | detector={args.detector}) ...")
    t_start = time.monotonic()
    step_idx = 0

    try:
        while not stop_flag and (time.monotonic() - t_start) < run_dur:
            t_loop = time.monotonic()
            rclpy.spin_once(node, timeout_sec=0.005)
            ok, bgr = cam.read()
            det_valid = False
            det_uv = None
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                det = detector.detect(rgb)
                if det.valid:
                    det_valid = True
                    det_uv = det.uv_px
                    if last_valid_xy is None or np.linalg.norm(det.xy_m - last_valid_xy) < 0.08:
                        last_valid_xy = det.xy_m.copy()

            q_cmd = latest_q.copy()
            if last_valid_xy is not None and latest_q is not None:
                q_cmd, _ = ctrl.step(latest_q, latest_qd, last_valid_xy, dt=dt)
                _publish(q_cmd)

            elapsed = time.monotonic() - t_start
            loop_ms = (time.monotonic() - t_loop) * 1000.0
            ee_xyz, _, _, _ = ctrl.kin.fk(latest_q[:5])

            if step_idx % 10 == 0:
                c_str = f"({last_valid_xy[0]*1000:5.1f},{last_valid_xy[1]*1000:+5.1f})mm" if last_valid_xy is not None else "WAITING"
                print(
                    f"  t={elapsed:5.2f}s | cube={c_str} | ee=({ee_xyz[0]*1000:5.1f},{ee_xyz[1]*1000:+5.1f},{ee_xyz[2]*1000:4.1f})mm | "
                    f"jaw={latest_q[5]:.2f}->{q_cmd[5]:.2f} | roll={q_cmd[4]:+.2f} | {loop_ms:4.1f}ms",
                    flush=True,
                )

            if csv_writer is not None:
                cx = last_valid_xy[0] * 1000.0 if last_valid_xy is not None else float("nan")
                cy = last_valid_xy[1] * 1000.0 if last_valid_xy is not None else float("nan")
                csv_writer.writerow([
                    round(elapsed, 3), int(det_valid), round(cx, 2), round(cy, 2),
                    round(ee_xyz[0]*1000, 2), round(ee_xyz[1]*1000, 2), round(ee_xyz[2]*1000, 2),
                    *[round(float(v), 4) for v in latest_q],
                    *[round(float(v), 4) for v in q_cmd],
                    round(loop_ms, 2),
                ])

            if bgr is not None and (vid_writer is not None or args.show):
                vis = bgr.copy()
                if det_uv is not None:
                    cv2.circle(vis, (int(det_uv[0]), int(det_uv[1])), 7, (0, 255, 0), 2)
                c_str = f"({last_valid_xy[0]*1000:.0f},{last_valid_xy[1]*1000:+.0f})mm" if last_valid_xy is not None else "NONE"
                cv2.putText(vis, f"{'DRY-RUN' if dry_run else 'V4 LIVE'} | t={elapsed:5.2f}s/{run_dur:.0f}s | cube={c_str}",
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
                cv2.putText(vis, f"ee=({ee_xyz[0]*1000:.0f},{ee_xyz[1]*1000:+.0f},{ee_xyz[2]*1000:.0f})mm jaw={latest_q[5]:.2f} det={int(det_valid)}",
                            (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 255, 200), 1)
                if vid_writer is not None:
                    vid_writer.write(vis)
                if args.show:
                    cv2.imshow("V4 Jetson Live", vis)
                    if cv2.waitKey(1) & 0xFF == 27:
                        stop_flag = True

            step_idx += 1
            rem = dt - (time.monotonic() - t_loop)
            if rem > 0:
                time.sleep(rem)
    finally:
        cam.release()
        if vid_writer is not None:
            vid_writer.release()
        if csv_file is not None:
            csv_file.close()
        if args.show:
            cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
        print("\n[DONE] Stopped cleanly.")
        if not args.no_record:
            print(f"  Saved telemetry CSV : {csv_path}")
            print(f"  Saved live video MP4: {mp4_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Lab 410 Jetson V4 48D RL Policy Runner")
    p.add_argument("--bundle", type=Path, default=KIT)
    p.add_argument("--self-test", action="store_true", help="Offline zero-hardware 48D NumPy inference & safety clamp test")
    p.add_argument("--dry-run", action="store_true", help="Torque-OFF live camera + ROS2 + RL test (publishes NOTHING)")
    p.add_argument("--mode", choices=("self_test", "ros2"), default="self_test")
    p.add_argument("--detector", choices=("opencv", "yolo", "hybrid"), default="opencv")
    p.add_argument("--homography", type=Path, default=KIT / "homography.json")
    p.add_argument("--hsv-config", type=Path, default=KIT / "config/hsv_default.yaml")
    p.add_argument("--yolo-model", type=Path, default=KIT / "models/vision_pose_best.pt")
    p.add_argument("--yolo-class", type=int, default=0, help="0=cube1, 1=cube2")
    p.add_argument("--yolo-conf", type=float, default=0.35)
    p.add_argument("--camera", default="csi", help="'csi' (Lab 410 default), '0' (USB), or '/top_cam' (ROS2)")
    p.add_argument("--flip-method", type=int, default=2, help="CSI nvvidconv flip-method (Lab 410 top camera needs 2 = 180 deg)")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--auto-start", action="store_true", help="Skip Enter confirmation after moving to ready pose")
    p.add_argument("--show", action="store_true", help="Show live OpenCV window during run")
    p.add_argument("--no-record", action="store_true", help="Disable automatic MP4 & CSV logging in logs/")
    args = p.parse_args()

    ctrl = PolicyController(args.bundle)
    if args.self_test or (args.mode == "self_test" and not args.dry_run):
        q = np.array(ctrl.ctrl["ready_rad"], dtype=np.float64)
        qd = np.zeros(6, dtype=np.float64)
        cube_xy = np.array([0.30, 0.00], dtype=np.float64)
        t0 = time.perf_counter()
        for _ in range(100):
            q_cmd, act = ctrl.step(q, qd, cube_xy)
        dt_ms = (time.perf_counter() - t0) * 10.0
        assert np.all(q_cmd >= ctrl.q_low - 1e-9) and np.all(q_cmd <= ctrl.q_high + 1e-9), "Joint clamp violated!"
        print(
            f"Jetson offline self-test OK | mode={ctrl.action_mode} | obs_dim={ctrl.manifest['obs_dim']} | "
            f"avg step={dt_ms:.3f} ms | sample q_cmd={np.round(q_cmd, 4)}"
        )
        return
    run_ros2_live(args, ctrl, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    main()
