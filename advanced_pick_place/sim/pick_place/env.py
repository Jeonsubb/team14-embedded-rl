"""Advanced Pick-and-place Gymnasium 환경 (week12 환경 구조를 바탕으로 작성).

action (4)  : [dx, dy, dz, grip] ∈ [-1, 1]
              dx,dy,dz → gripperframe 이동 요청, grip > 0 닫기 / <= 0 열기
observation : observation.py 의 28차원 벡터
한 step     : 0.05 s (20 Hz), 에피소드 최대 600 step = 30 s
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import yaml

from .geometry import bottom_corners, fold_yaw_90, quat_wxyz_from_yaw, yaw_from_rotation
from .observation import OBS_SIZE, build_observation, estimate_cube_z
from .reward import REWARDS, advanced_milestone, advanced_potential
from .robot import GRIPPER, WRIST_ROLL, ActionMapper, ArmKinematics, name_id
from .success import SuccessChecker

IMAGE_W, IMAGE_H = 640, 480


def project_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(path: Optional[str | Path] = None) -> dict:
    path = Path(path or project_dir() / "config.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, *, config: Optional[dict] = None, config_path=None,
                 reward_mode: Optional[str] = None, render_mode: Optional[str] = None) -> None:
        super().__init__()
        self.cfg = config or load_config(config_path)
        task = self.cfg["task"]
        self.task = task
        self.render_mode = render_mode
        self.reward_mode = reward_mode or self.cfg["reward"]["mode"]
        self._reward_fn = REWARDS[self.reward_mode]

        self.model = mujoco.MjModel.from_xml_path(str(project_dir() / "models" / "pick_scene.xml"))
        self.data = mujoco.MjData(self.model)
        self.kin = ArmKinematics(self.model, task["control"]["ik"], task["control"]["gripper"])
        self.mapper = ActionMapper(self.kin, task["control"])
        self.checker = SuccessChecker(task)

        m = self.model
        self.joint_qadr = self.kin.qpos_adr
        self.actuator_ids = np.array([name_id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                                      for n in ("shoulder_pan", "shoulder_lift", "elbow_flex",
                                                "wrist_flex", "wrist_roll", "gripper")])
        self.cube_body = name_id(m, mujoco.mjtObj.mjOBJ_BODY, "object_cube")
        self.cube_geom = name_id(m, mujoco.mjtObj.mjOBJ_GEOM, "object_cube_geom")
        cube_joint = name_id(m, mujoco.mjtObj.mjOBJ_JOINT, "object_cube_free")
        self.cube_qadr = int(m.jnt_qposadr[cube_joint])
        self.cube_dadr = int(m.jnt_dofadr[cube_joint])
        self.base_site = name_id(m, mujoco.mjtObj.mjOBJ_SITE, "baseframe")

        # 접촉 판정용 geom 묶음
        robot_root = name_id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        fixed_jaw_body = name_id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        moving_jaw_body = name_id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
        self.robot_geoms = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == robot_root}
        self.fixed_jaw_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == fixed_jaw_body}
        self.moving_jaw_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == moving_jaw_body}
        self.nominal_friction = m.geom_friction[self.cube_geom].copy()
        self.nominal_mass = float(m.body_mass[self.cube_body])

        ctrl = task["control"]
        self.frame_skip = int(ctrl["frame_skip"])
        self.max_steps = int(task["success"]["max_steps"])
        self.surface_z = float(task["surface_z_m"])
        self.half = float(task["cube_half_size_m"])
        self.goal_xy = np.asarray(task["goal"]["center_xy"], dtype=np.float64)
        self.open_rad = float(ctrl["gripper"]["open_rad"])

        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_SIZE,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.metadata = dict(self.metadata)
        self.metadata["render_fps"] = round(1.0 / (m.opt.timestep * self.frame_skip))

        self.steps = 0
        self.prev_action = np.zeros(4)
        self.start_pose = (0.0, 0.0, 0.0)
        self.failure_reason = ""
        self._obs_noise = np.zeros(3)
        self._renderer: Optional[mujoco.Renderer] = None
        self._renderer_size = (0, 0)

    # ================================================================ 상태 읽기
    def q6(self) -> np.ndarray:
        return self.data.qpos[self.joint_qadr].copy()

    def _base_rot(self) -> np.ndarray:
        return self.data.site_xmat[self.base_site].reshape(3, 3)

    def to_base(self, p_world) -> np.ndarray:
        return self._base_rot().T @ (np.asarray(p_world) - self.data.site_xpos[self.base_site])

    def to_world(self, p_base) -> np.ndarray:
        return self.data.site_xpos[self.base_site] + self._base_rot() @ np.asarray(p_base)

    def cube_position(self) -> np.ndarray:
        return self.to_base(self.data.xpos[self.cube_body])

    def cube_rotation(self) -> np.ndarray:
        return self._base_rot().T @ self.data.xmat[self.cube_body].reshape(3, 3)

    def cube_yaw(self) -> float:
        return fold_yaw_90(yaw_from_rotation(self.cube_rotation()))

    def eef_position(self) -> np.ndarray:
        self.kin.set_joints(self.q6())
        return self.kin.eef_position()

    def _contacts(self) -> tuple[bool, bool]:
        """(두 턱이 모두 큐브에 닿음, 로봇 어딘가가 큐브에 닿음)"""
        fixed = moving = any_robot = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.cube_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.cube_geom else g1
            if other in self.robot_geoms:
                any_robot = True
            fixed |= other in self.fixed_jaw_geoms
            moving |= other in self.moving_jaw_geoms
        return fixed and moving, any_robot

    # ================================================================ reset
    def _place_cube(self, xy, yaw) -> None:
        world = self.to_world([xy[0], xy[1], self.surface_z + self.half + 0.0005])
        self.data.qpos[self.cube_qadr:self.cube_qadr + 3] = world
        self.data.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = quat_wxyz_from_yaw(yaw)
        self.data.qvel[self.cube_dadr:self.cube_dadr + 6] = 0.0

    def _ready_joints(self) -> tuple[np.ndarray, float]:
        robot = self.task["robot"]
        q = np.asarray(robot["initial_qpos"], dtype=np.float64)
        q[WRIST_ROLL] = float(self.task["control"]["wrist_roll"].get("base_rad", q[WRIST_ROLL]))
        q[GRIPPER] = self.open_rad
        best, err = q, float("inf")
        for _ in range(4):     # 여러 번 반복하면 하향 자세가 더 정확해진다
            best, err = self.kin.solve_ik(robot["ready_xyz"], best)
        return best, err

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        spawn = self.task["cube_spawn"]
        rnd = self.task["randomization"]
        ready_q, ready_err = self._ready_joints()
        if ready_err > 0.005:
            raise RuntimeError(f"준비 자세 IK 실패 (오차 {ready_err*1000:.1f} mm): robot.ready_xyz 확인")

        for _ in range(int(self.task["robot"]["max_reset_attempts"])):
            x = self.np_random.uniform(*spawn["x"])
            y = self.np_random.uniform(*spawn["y"])
            yaw = self.np_random.uniform(*spawn["yaw"])
            noise = float(spawn.get("extra_noise_m", 0.0))
            if noise > 0:
                x += self.np_random.uniform(-noise, noise)
                y += self.np_random.uniform(-noise, noise)
            if "cube_pose" in options:            # 실물 배치를 그대로 재현할 때
                x, y, yaw = options["cube_pose"]

            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self.joint_qadr] = ready_q
            self.data.ctrl[self.actuator_ids] = ready_q
            # mj_resetData 직후에는 baseframe 위치·회전이 0으로 지워져 있다.
            # mj_forward로 먼저 계산해야 base_link → world 변환이 맞는다 (안 하면 큐브가 원점에 놓임)
            mujoco.mj_forward(self.model, self.data)
            self._place_cube((x, y), yaw)
            mujoco.mj_forward(self.model, self.data)
            if self._contacts()[1]:
                continue
            break
        else:
            raise RuntimeError("유효한 시작 배치를 만들지 못했습니다")

        # 도메인 무작위화 (비교실험용)
        m = self.model
        if rnd.get("enabled", False):
            m.geom_friction[self.cube_geom, 0] = self.nominal_friction[0] * self.np_random.uniform(*rnd["friction_scale"])
            m.body_mass[self.cube_body] = self.nominal_mass * self.np_random.uniform(*rnd["mass_scale"])
        else:
            m.geom_friction[self.cube_geom] = self.nominal_friction
            m.body_mass[self.cube_body] = self.nominal_mass

        for _ in range(20):           # 큐브가 바닥에 자리잡도록 잠깐 진행
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0

        obs_cfg = self.task["observation"]
        self._obs_noise = np.array([
            self.np_random.normal(0, obs_cfg["noise_xy_m"]) if obs_cfg["noise_xy_m"] > 0 else 0.0,
            self.np_random.normal(0, obs_cfg["noise_xy_m"]) if obs_cfg["noise_xy_m"] > 0 else 0.0,
            self.np_random.normal(0, obs_cfg["noise_yaw_rad"]) if obs_cfg["noise_yaw_rad"] > 0 else 0.0,
        ])
        self.steps = 0
        self.prev_action = np.zeros(4)
        self.failure_reason = ""
        self.start_pose = (float(x), float(y), float(yaw))
        self.mapper.reset(self.q6())
        self.checker.reset()
        if self.reward_mode == "advanced":
            cube = self.cube_position()
            self._previous_potential = advanced_potential(self._advanced_state(
                self.eef_position(), cube, self.cube_rotation(), float(self.q6()[GRIPPER])))
            self._best_milestone = 0.0
            self._previous_cube_xy = cube[:2].copy()
        return self._observation(), self._info(0.0, {})

    # ================================================================ 관측
    def observed_cube(self) -> tuple[float, float, float]:
        """카메라가 보는 것처럼 큐브 x, y, yaw (+잡음)."""
        p = self.cube_position()
        return (float(p[0] + self._obs_noise[0]), float(p[1] + self._obs_noise[1]),
                fold_yaw_90(self.cube_yaw() + self._obs_noise[2]))

    def _observation(self) -> np.ndarray:
        q = self.q6()
        self.kin.set_joints(q)
        eef = self.kin.eef_position()
        cx, cy, cyaw = self.observed_cube()
        grasp_est = self.mapper.grasp_estimate(float(q[GRIPPER]))
        cz = estimate_cube_z(grasp_est, float(eef[2]), self.surface_z, self.half,
                             float(self.task["observation"]["grasp_z_offset_m"]))
        return build_observation(
            q6=q, joint_ranges=self.kin.ranges, eef_xyz=eef, cube_xy=(cx, cy), cube_yaw=cyaw,
            cube_z=cz, goal_xy=self.goal_xy, gripper_closed_cmd=self.mapper.closed,
            grasp_estimate=grasp_est, previous_action=self.prev_action,
            time_fraction=self.steps / self.max_steps)

    # ================================================================ step
    def _advanced_state(self, eef, cube, rotation, gripper_rad: float) -> dict:
        st = self.checker.state
        bottom = bottom_corners(cube, rotation, self.half)
        extent = float(np.max(np.abs(bottom[:, :2] - self.goal_xy)))
        close = float(self.task["control"]["gripper"]["close_rad"])
        opening = float(np.clip((gripper_rad - close) / (self.checker.release_rad - close), 0, 1))
        return {
            "eef": eef, "cube": cube, "goal_xy": self.goal_xy,
            "grasped": st.grasped, "lifted": st.lifted, "carried": st.carried, "placed": st.placed,
            "inside": st.inside, "lowered": st.lowered,
            "hold_count": st.hold_count, "hold_steps": self.checker.hold_steps,
            "bottom_height": float(np.min(bottom[:, 2])) - self.surface_z,
            "bottom_tilt": float(np.ptp(bottom[:, 2])),
            "lift_margin": self.checker.lift_margin,
            "goal_overflow": max(0.0, extent - self.checker.goal_half),
            "opening": opening,
        }

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(4), -1.0, 1.0)
        _, _, cyaw = self.observed_cube()
        result = self.mapper.apply(action, self.q6(), cyaw)
        self.data.ctrl[self.actuator_ids] = result.joint_targets
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1

        both_jaws, robot_touch = self._contacts()
        cube = self.cube_position()
        rotation = self.cube_rotation()
        gripper_rad = float(self.q6()[GRIPPER])
        st = self.checker.update(cube_center=cube, cube_rotation=rotation,
                                 gripper_rad=gripper_rad,
                                 both_jaws_touch=both_jaws, robot_touches_cube=robot_touch)
        failure = self._check_failure(cube)
        eef = self.eef_position()
        reward_step = {
            "eef": eef, "cube": cube, "goal_xy": self.goal_xy,
            "grasped": st.grasped, "lifted": st.lifted,
            "cube_height": float(cube[2] - (self.surface_z + self.half)),
            "inside": st.inside, "released": st.released, "placed": st.placed,
            "success": st.success, "failure": failure,
            "action": action, "previous_action": self.prev_action,
        }
        if self.reward_mode == "advanced":
            advanced = self._advanced_state(eef, cube, rotation, gripper_rad)
            potential = advanced_potential(advanced)
            best_milestone = max(self._best_milestone, advanced_milestone(advanced))
            push_fraction = 0.0
            if robot_touch and not st.grasped and not st.lifted:
                displacement = np.linalg.norm(cube[:2] - self._previous_cube_xy)
                push_fraction = float(np.clip((displacement - 0.0005) / 0.005, 0, 1))
            reward_step.update(potential=potential, previous_potential=self._previous_potential,
                               milestone_gain=best_milestone - self._best_milestone,
                               push_fraction=push_fraction,
                               gamma=float(self.cfg["training"]["gamma"]))
            self._previous_potential = potential
            self._best_milestone = best_milestone
            self._previous_cube_xy = cube[:2].copy()
        reward, terms = self._reward_fn(reward_step, self.cfg["reward"])
        self.prev_action = action.copy()
        terminated = bool(st.success or failure)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        if truncated:
            self.failure_reason = "timeout_30s"
        info = self._info(reward, terms)
        info["ik_error"] = result.ik_error
        info["ik_rejected"] = result.ik_rejected
        return self._observation(), float(reward), terminated, truncated, info

    def _check_failure(self, cube) -> bool:
        b = self.task["fail_bounds"]
        if not (b["x"][0] <= cube[0] <= b["x"][1] and b["y"][0] <= cube[1] <= b["y"][1]):
            self.failure_reason = "cube_out_of_bounds"
            return True
        if cube[2] > b["max_z_m"] or cube[2] < self.surface_z - 0.02:
            self.failure_reason = "cube_invalid_height"
            return True
        return False

    def _info(self, reward: float, terms: dict) -> dict[str, Any]:
        st = self.checker.state
        return {
            "is_success": bool(st.success),
            "stage": int(st.stage),
            "lifted": bool(st.lifted),
            "grasped": bool(st.grasped),
            "placed": bool(st.placed),
            "hold_count": int(st.hold_count),
            "failure_reason": self.failure_reason,
            "sim_time_s": self.steps * self.model.opt.timestep * self.frame_skip,
            "start_x": self.start_pose[0], "start_y": self.start_pose[1], "start_yaw": self.start_pose[2],
            "cube_position": self.cube_position().copy(),
            "reward_terms": dict(terms),
        }

    # ================================================================ 렌더링
    def render_camera(self, camera: str = "top_view", width: int = IMAGE_W, height: int = IMAGE_H) -> np.ndarray:
        if self._renderer is None or self._renderer_size != (width, height):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._renderer_size = (width, height)
        option = mujoco.MjvOption()
        option.geomgroup[4] = 1
        if camera == "side":
            cam = mujoco.MjvCamera()
            cam.lookat[:] = self.to_world([0.33, 0.0, 0.03])
            cam.distance, cam.azimuth, cam.elevation = 0.55, 150.0, -25.0
            self._renderer.update_scene(self.data, camera=cam, scene_option=option)
        else:
            self._renderer.update_scene(self.data, camera=camera, scene_option=option)
        return self._renderer.render().copy()

    def render(self):
        if self.render_mode == "rgb_array":
            return self.render_camera("top_view")
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
