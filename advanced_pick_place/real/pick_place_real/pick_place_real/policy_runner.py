#!/usr/bin/env python3
"""실물 정책 실행: 관측 → SAC 정책 → IK → /joint_targets.   [PC(WSL)에서 실행]

시뮬레이션과 '똑같은' 코드를 쓴다:
  pick_place.robot.ArmKinematics / ActionMapper   (action → 관절 목표, 손목 정렬, 그리퍼)
  pick_place.observation.build_observation        (28차원 관측)
그래서 sim_dir(시뮬 폴더) 경로가 필요하고, PC venv에 mujoco·stable-baselines3가 있어야 한다.

구독: /real/joint_states (sensor_msgs/JointState)  ← Jetson arm_io
      /pick/cube_pose    (geometry_msgs/Pose2D)    ← Jetson cube_pose_node
발행: /joint_targets     (sensor_msgs/JointState)  → Jetson arm_io
서비스(std_srvs/Trigger):
  /pick/home   준비 자세로 이동 (그리퍼 열림)
  /pick/start  한 회차 시작 (30초 후 자동 종료)
  /pick/stop   즉시 정지 (현재 자세 유지)
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose2D
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
import yaml

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


class PolicyRunner(Node):
    def __init__(self) -> None:
        super().__init__("policy_runner")
        self.declare_parameter("config_path", str(Path("~/pick/real.yaml").expanduser()))
        self.declare_parameter("policy_path", "")
        cfg = yaml.safe_load(Path(self.get_parameter("config_path").value).expanduser().read_text(encoding="utf-8"))
        rc = cfg["policy_runner"]
        self.rc = rc

        # ---- 시뮬레이션 코드 불러오기 (같은 IK / 관측 / action 변환)
        sim_dir = Path(rc["sim_dir"]).expanduser().resolve()
        sys.path.insert(0, str(sim_dir))
        import mujoco
        from pick_place.env import load_config
        from pick_place.observation import build_observation, estimate_cube_z
        from pick_place.robot import ActionMapper, ArmKinematics, GRIPPER, WRIST_ROLL
        self.build_observation, self.estimate_cube_z, self.GRIPPER = build_observation, estimate_cube_z, GRIPPER
        self.sim_cfg = load_config(sim_dir / "config.yaml")
        task = self.sim_cfg["task"]
        model = mujoco.MjModel.from_xml_path(str(sim_dir / "models" / "pick_scene.xml"))
        self.kin = ArmKinematics(model, task["control"]["ik"], task["control"]["gripper"])
        self.mapper = ActionMapper(self.kin, task["control"])
        self.surface_z = float(task["surface_z_m"])
        self.half = float(task["cube_half_size_m"])
        self.goal_xy = np.asarray(task["goal"]["center_xy"], dtype=np.float64)
        self.grasp_off = float(task["observation"]["grasp_z_offset_m"])
        self.max_steps = int(task["success"]["max_steps"])

        # ---- 정책
        from stable_baselines3 import SAC
        policy_path = self.get_parameter("policy_path").value or rc["policy_path"]
        policy_path = Path(policy_path).expanduser()
        self.policy = SAC.load(str(policy_path), device="cpu")
        self.get_logger().info(f"정책 로드: {policy_path}")

        # ---- 준비 자세 (시뮬 reset과 같은 계산)
        q = np.asarray(task["robot"]["initial_qpos"], dtype=np.float64)
        q[WRIST_ROLL] = float(task["control"]["wrist_roll"].get("base_rad", q[WRIST_ROLL]))
        q[GRIPPER] = float(task["control"]["gripper"]["open_rad"])
        for _ in range(4):
            q, err = self.kin.solve_ik(task["robot"]["ready_xyz"], q)
        self.ready_q = q
        self.get_logger().info(f"준비 자세 {np.round(q, 3).tolist()} (IK 오차 {err*1000:.1f} mm)")

        # ---- 상태
        self.q = None
        self.q_time = 0.0
        self.cube = None          # (x, y, yaw)
        self.cube_time = 0.0
        self.mode = "idle"        # idle / home / run
        self.step_count = 0
        self.prev_action = np.zeros(4)
        self.log_writer = None
        self.log_file = None

        self.target_pub = self.create_publisher(JointState, rc["joint_target_topic"], 10)
        self.create_subscription(JointState, rc["joint_state_topic"], self.on_joints, 10)
        self.create_subscription(Pose2D, cfg["cube_pose"]["topic"], self.on_cube, 10)
        self.create_service(Trigger, "/pick/home", self.on_home)
        self.create_service(Trigger, "/pick/start", self.on_start)
        self.create_service(Trigger, "/pick/stop", self.on_stop)
        self.create_timer(1.0 / float(rc["rate_hz"]), self.tick)
        self.get_logger().info("준비 완료: /pick/home → /pick/start")

    # ------------------------------------------------------------ 콜백
    def on_joints(self, msg: JointState) -> None:
        values = dict(zip(msg.name, msg.position))
        if all(n in values for n in JOINT_NAMES):
            self.q = np.array([values[n] for n in JOINT_NAMES], dtype=np.float64)
            self.q_time = time.monotonic()

    def on_cube(self, msg: Pose2D) -> None:
        self.cube = (msg.x, msg.y, msg.theta)
        self.cube_time = time.monotonic()

    def publish_targets(self, q6) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES)
        msg.position = [float(v) for v in q6]
        self.target_pub.publish(msg)

    def on_home(self, _req, res):
        self.close_log()
        self.mode = "home"
        res.success, res.message = True, "준비 자세로 이동"
        return res

    def on_start(self, _req, res):
        if self.q is None or time.monotonic() - self.q_time > self.rc["joint_timeout_s"]:
            res.success, res.message = False, "관절 상태가 없습니다 (arm_io 확인)"
            return res
        if self.cube is None:
            res.success, res.message = False, "큐브가 검출되지 않았습니다 (cube_pose_node 확인)"
            return res
        self.mapper.reset(self.q)
        self.prev_action[:] = 0.0
        self.step_count = 0
        self.open_log()
        self.mode = "run"
        res.success, res.message = True, "회차 시작"
        return res

    def on_stop(self, _req, res):
        self.mode = "idle"
        if self.q is not None:
            self.publish_targets(self.q)
        self.close_log()
        res.success, res.message = True, "정지"
        return res

    # ------------------------------------------------------------ 로그
    def open_log(self) -> None:
        log_dir = Path(self.rc["log_dir"]).expanduser()
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"episode_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.log_file = path.open("w", newline="")
        self.log_writer = csv.writer(self.log_file)
        self.log_writer.writerow(["t", *[f"q_{n}" for n in JOINT_NAMES], "cube_x", "cube_y", "cube_yaw",
                                  "cube_visible", "grasp_est", "a_dx", "a_dy", "a_dz", "a_grip",
                                  *[f"tgt_{n}" for n in JOINT_NAMES], "ik_error"])
        self.get_logger().info(f"로그: {path}")

    def close_log(self) -> None:
        if self.log_file is not None:
            self.log_file.close()
            self.log_file, self.log_writer = None, None

    # ------------------------------------------------------------ 주기 실행 (20 Hz)
    def tick(self) -> None:
        now = time.monotonic()
        if self.q is None or now - self.q_time > self.rc["joint_timeout_s"]:
            if self.mode == "run":
                self.get_logger().warn("관절 상태 끊김 → 정지")
                self.mode = "idle"
                self.close_log()
            return
        if self.mode == "home":
            self.publish_targets(self.ready_q)
            if np.max(np.abs(self.q - self.ready_q)) < 0.03:
                self.get_logger().info("준비 자세 도착")
                self.mode = "idle"
            return
        if self.mode != "run":
            return

        q = self.q.copy()
        self.kin.set_joints(q)
        eef = self.kin.eef_position()
        grasp_est = self.mapper.grasp_estimate(float(q[self.GRIPPER]))
        visible = self.cube is not None and now - self.cube_time <= self.rc["cube_timeout_s"]
        cx, cy, cyaw = self.cube
        if not visible and grasp_est:
            cx, cy = float(eef[0]), float(eef[1])   # 잡고 있으면 그리퍼에 가려도 손끝과 함께 움직인다
        cz = self.estimate_cube_z(grasp_est, float(eef[2]), self.surface_z, self.half, self.grasp_off)
        obs = self.build_observation(
            q6=q, joint_ranges=self.kin.ranges, eef_xyz=eef, cube_xy=(cx, cy), cube_yaw=cyaw, cube_z=cz,
            goal_xy=self.goal_xy, gripper_closed_cmd=self.mapper.closed, grasp_estimate=grasp_est,
            previous_action=self.prev_action, time_fraction=self.step_count / self.max_steps,
            cube_visible=visible)
        action, _ = self.policy.predict(obs, deterministic=True)
        result = self.mapper.apply(action, q, cyaw)
        self.publish_targets(result.joint_targets)
        self.prev_action = np.asarray(action, dtype=np.float64)
        self.step_count += 1
        if self.log_writer is not None:
            self.log_writer.writerow([f"{self.step_count / self.rc['rate_hz']:.2f}", *np.round(q, 4),
                                      round(cx, 4), round(cy, 4), round(math.degrees(cyaw), 1), int(visible),
                                      int(grasp_est), *np.round(action, 3), *np.round(result.joint_targets, 4),
                                      round(result.ik_error, 4)])
        if self.step_count >= self.rc["max_episode_s"] * self.rc["rate_hz"]:
            self.get_logger().info("30초 경과 → 회차 종료 (자세 유지)")
            self.mode = "idle"
            self.close_log()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PolicyRunner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close_log()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
