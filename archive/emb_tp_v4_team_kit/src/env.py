"""V2 Gymnasium environment for Advanced Pick-and-Place: Asymmetric SAC, strict zero-drag, slow-Jetson DR.

- action_mode:
  * 'ee_delta'    (Candidate B): 5D [dx, dy, dz, dpitch, grip_target] -> 5-DOF IK + direct velocity-limited gripper
  * 'joint_delta' (Candidate A): 6D [dq0..dq4, grip_target] -> bounded joint targets + direct velocity-limited gripper
- obs_mode:
  * 'dict' (default): {'actor': 45D real Jetson sensors only, 'critic': 59D actor + privileged MuJoCo states}
  * 'flat': actor sensors only
- vision_mode:
  * 'exact_xy': simulator ground-truth cube XY (with optional slow-Jetson noise/parallax/delay/10Hz-hold/occlusion DR)
  * 'rgb':      rendered 640x480 top_view RGB -> OpenCV detector -> base_link XY
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import yaml

from .kinematics import ArmKinematics
from .reward import compute_potential, compute_reward
from .task_metrics import (
    GoalGeometry,
    PhysicalState,
    StepEvents,
    TaskMetrics,
    cube_corners_and_footprint,
)
from .vision import CameraModel, OpenCVCubeDetector

ROOT = Path(__file__).resolve().parents[1]

GRIP_LOW_RAD = 0.04
GRIP_HIGH_RAD = 0.68


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class PickPlaceEnv(gym.Env):
    """Single-cube Advanced Pick-and-Place MuJoCo environment (V2)."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        *,
        action_mode: str = "ee_delta",
        obs_mode: str = "dict",
        vision_mode: str = "exact_xy",
        curriculum_scale: float = 1.0,
        reverse_prob: float = 0.0,
        reverse_mode: str = "mix",
        episode_duration_s: float | None = None,
        xy_noise_std_m: float = 0.0,
        obs_delay_steps: int = 0,
        obs_delay_max: int = 0,
        camera_stride_max: int = 1,
        occlusion_prob: float = 0.0,
        parallax_scale: float = 0.0,
        q_noise_std_rad: float = 0.0,
        domain_rand: bool = False,
        floor_collision_pen: float = -0.40,
        ungrasped_slide_weight: float = -30.0,
        config_dir: Path | None = None,
        render_mode: str | None = None,
    ):
        super().__init__()
        if action_mode not in ("ee_delta", "joint_delta"):
            raise ValueError(f"Unsupported action_mode: {action_mode}")
        if obs_mode not in ("dict", "flat"):
            raise ValueError(f"Unsupported obs_mode: {obs_mode}")
        if vision_mode not in ("exact_xy", "rgb"):
            raise ValueError(f"Unsupported vision_mode: {vision_mode}")

        cfg_dir = ROOT / "config" if config_dir is None else Path(config_dir)
        self.task_cfg = load_yaml(cfg_dir / "task.yaml")
        self.ctrl_cfg = load_yaml(cfg_dir / "control.yaml")

        self.action_mode = action_mode
        self.obs_mode = obs_mode
        self.vision_mode = vision_mode
        self.curriculum_scale = float(np.clip(curriculum_scale, 0.0, 1.0))
        self.reverse_prob = float(np.clip(reverse_prob, 0.0, 1.0))
        self.reverse_mode = reverse_mode
        self.xy_noise_std_m = float(xy_noise_std_m)
        self.obs_delay_steps = int(obs_delay_steps)
        self.obs_delay_max = max(int(obs_delay_max), self.obs_delay_steps)
        self.camera_stride_max = max(1, int(camera_stride_max))
        self.occlusion_prob = float(occlusion_prob)
        self.parallax_scale = float(parallax_scale)
        self.q_noise_std_rad = float(q_noise_std_rad)
        self.domain_rand = bool(domain_rand)
        self.floor_collision_pen = float(floor_collision_pen)
        self.ungrasped_slide_weight = float(ungrasped_slide_weight)
        self.render_mode = render_mode

        # Load official MuJoCo scene
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "models/pick_place_scene.xml"))
        self.data = mujoco.MjData(self.model)
        self.base_cube_friction = self.model.geom_friction[self.model.geom(self.task_cfg["cube_geom"]).id].copy()
        self.base_cube_mass = float(self.model.body_mass[self.model.body(self.task_cfg["cube_body"]).id])

        # Control timing
        self.dt = float(self.model.opt.timestep)
        self.hz = float(self.ctrl_cfg["policy_hz"])
        self.frame_skip = int(round(1.0 / (self.hz * self.dt)))
        self.check_stride = 5  # 100 Hz contact & metric checks inside 20 Hz step
        self.duration_s = float(self.task_cfg["duration_s"] if episode_duration_s is None else episode_duration_s)
        self.max_steps = int(round(self.duration_s * self.hz))

        # Joint & actuator contract
        self.joint_names = tuple(self.ctrl_cfg["joint_names"])
        if [self.model.joint(i).name for i in range(6)] != list(self.joint_names):
            raise ValueError("Model joint order does not match control.yaml")
        self.q_low = np.array(self.ctrl_cfg["joint_low_rad"], dtype=np.float64)
        self.q_high = np.array(self.ctrl_cfg["joint_high_rad"], dtype=np.float64)
        self.ready_q = np.array(self.ctrl_cfg["ready_rad"], dtype=np.float64)
        self.base_max_vel = np.array(self.ctrl_cfg["max_velocity_rad_s"], dtype=np.float64)
        self.max_vel = self.base_max_vel.copy()

        if (self.q_low < self.model.actuator_ctrlrange[:, 0] - 1e-6).any() or (
            self.q_high > self.model.actuator_ctrlrange[:, 1] + 1e-6
        ).any():
            raise ValueError("control.yaml joint bounds exceed model actuator limits")

        # Pure-NumPy kinematics (identical to Jetson runtime)
        self.kin = ArmKinematics(self.q_low, self.q_high)

        # Action & Observation spaces
        self.ee_delta_xyz = np.array(self.ctrl_cfg["ee_delta_xyz_m"], dtype=np.float64)
        self.ee_delta_pitch = float(self.ctrl_cfg["ee_delta_pitch_rad"])
        self.ee_ws_low = np.array(self.ctrl_cfg["ee_ws_low"], dtype=np.float64)
        self.ee_ws_high = np.array(self.ctrl_cfg["ee_ws_high"], dtype=np.float64)
        self.xy_center = 0.5 * (self.ee_ws_low[:2] + self.ee_ws_high[:2])
        self.xy_half = 0.5 * (self.ee_ws_high[:2] - self.ee_ws_low[:2])
        self.ee_pitch_low = float(self.ctrl_cfg["ee_pitch_low_rad"])
        self.ee_pitch_high = float(self.ctrl_cfg["ee_pitch_high_rad"])
        self.ee_max_lead = float(self.ctrl_cfg["ee_max_lead_m"])

        self.joint_delta = np.array(self.ctrl_cfg["joint_delta_rad"], dtype=np.float64)
        self.joint_max_lead = float(self.ctrl_cfg["joint_max_lead_rad"])

        self.act_dim = 5 if action_mode == "ee_delta" else 6
        self.actor_dim = 43 + self.act_dim  # 48 for B (+cube_rel_gap_xy +cube_goal_margin), 49 for A
        self.priv_dim = 14                  # 12 core + gap_dist + signed gap_dz
        self.critic_dim = self.actor_dim + self.priv_dim  # 62 for B, 63 for A
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.act_dim,), dtype=np.float32)
        if obs_mode == "dict":
            self.observation_space = spaces.Dict(
                {
                    "actor": spaces.Box(-5.0, 5.0, shape=(self.actor_dim,), dtype=np.float32),
                    "critic": spaces.Box(-5.0, 5.0, shape=(self.critic_dim,), dtype=np.float32),
                }
            )
        else:
            self.observation_space = spaces.Box(-5.0, 5.0, shape=(self.actor_dim,), dtype=np.float32)

        # Geometry IDs
        self.cube_gid = self.model.geom(self.task_cfg["cube_geom"]).id
        self.cube_bid = self.model.body(self.task_cfg["cube_body"]).id
        self.floor_gid = self.model.geom(self.task_cfg["floor_geom"]).id
        self.gripper_bid = self.model.body("gripper").id
        self.cube_half = self.model.geom_size[self.cube_gid].copy()

        goal_sid = self.model.site(self.task_cfg["goal_site"]).id
        mujoco.mj_forward(self.model, self.data)
        self.goal = GoalGeometry(
            center=self.data.site_xpos[goal_sid].copy(),
            rotation=self.data.site_xmat[goal_sid].reshape(3, 3).copy(),
            half_width=self.model.site_size[goal_sid, :2].copy(),
            up=self.data.site_xmat[goal_sid].reshape(3, 3)[:, 2].copy(),
        )
        self.floor_z = float(self.goal.center[2])

        names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.fixed_mask = np.array([n.startswith("fixed_jaw_collision_") for n in names], dtype=bool)
        self.moving_mask = np.array([n.startswith("moving_jaw_collision_") for n in names], dtype=bool)
        base_bid = self.model.body("base").id
        mov_bid = self.model.body("moving_jaw_so101_v1").id
        self.robot_mask = (self.model.geom_bodyid >= base_bid) & (self.model.geom_bodyid <= mov_bid)

        # Vision setup
        self.cam_model = CameraModel.from_mujoco(self.model, self.data, "top_view", 640, 480)
        self.cube_top_z = self.floor_z + 2.0 * float(self.cube_half[2])
        self.rgb_detector = OpenCVCubeDetector(self.cam_model, self.cube_top_z)
        self.renderer: mujoco.Renderer | None = None

        # Runtime state
        self.metrics = TaskMetrics(self.task_cfg)
        self.q_cmd = self.ready_q.copy()
        self.q_target = self.ready_q.copy()
        self.ee_cmd = np.zeros(3, dtype=np.float64)
        self.pitch_cmd = 0.70
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)
        self.last_valid_xy = self.goal.center[:2].copy()
        self.xy_history: list[np.ndarray] = []
        self.ep_obs_delay = self.obs_delay_steps
        self.ep_cam_stride = 1
        self.step_count = 0
        self.drop_count = 0
        self.floor_collision_steps = 0
        self.last_ik_err = 0.0
        self.initial_placement: dict[str, float] = {}
        self.last_state: PhysicalState | None = None
        self.prev_phi = 0.0

    def set_reverse_prob(self, prob: float) -> None:
        self.reverse_prob = float(np.clip(prob, 0.0, 1.0))

    def set_curriculum_scale(self, scale: float) -> None:
        self.curriculum_scale = float(np.clip(scale, 0.0, 1.0))

    def _norm_q(self, q: np.ndarray) -> np.ndarray:
        return 2.0 * (q - self.q_low) / (self.q_high - self.q_low) - 1.0

    def _get_contacts(self, cube_pos: np.ndarray) -> tuple[bool, bool, bool, bool, bool, bool]:
        ncon = int(self.data.ncon)
        if ncon == 0:
            return False, False, False, False, False, False
        c = self.data.contact
        g1 = c.geom1[:ncon]
        g2 = c.geom2[:ncon]
        active = (c.dist[:ncon] <= 1.0e-4) & (c.efc_address[:ncon] >= 0)
        if not np.any(active):
            return False, False, False, False, False, False
        idx = np.nonzero(active)[0]
        g1a = g1[idx]
        g2a = g2[idx]
        c_is_1 = g1a == self.cube_gid
        c_is_2 = g2a == self.cube_gid
        other = np.concatenate((g2a[c_is_1], g1a[c_is_2]))
        fixed_c = bool(self.fixed_mask[other].any()) if other.size else False
        moving_c = bool(self.moving_mask[other].any()) if other.size else False
        floor_c = bool(np.any(other == self.floor_gid)) if other.size else False
        robot_c = bool(self.robot_mask[other].any()) if other.size else False
        floor_col = bool(
            np.any((self.robot_mask[g1a] & (g2a == self.floor_gid)) | (self.robot_mask[g2a] & (g1a == self.floor_gid)))
        )
        # Exact MuJoCo physics downward top-press check (zero mm threshold!)
        top_press = False
        if robot_c:
            z_top_thresh = float(cube_pos[2] + 0.6 * float(self.cube_half[2]))
            for ci in idx:
                cg1, cg2 = int(g1[ci]), int(g2[ci])
                if cg1 == self.cube_gid and self.robot_mask[cg2]:
                    # frame[:3] points geom1(cube) -> geom2(robot), so normal on cube is -frame[:3]
                    nz_on_cube = -float(c.frame[ci, 2])
                    cz = float(c.pos[ci, 2])
                    if cz > z_top_thresh and nz_on_cube < -0.65:
                        top_press = True
                        break
                elif cg2 == self.cube_gid and self.robot_mask[cg1]:
                    # frame[:3] points geom1(robot) -> geom2(cube), so normal on cube is +frame[:3]
                    nz_on_cube = float(c.frame[ci, 2])
                    cz = float(c.pos[ci, 2])
                    if cz > z_top_thresh and nz_on_cube < -0.65:
                        top_press = True
                        break
        return fixed_c, moving_c, floor_c, robot_c, top_press, floor_col

    def _snapshot(self, sim_time: float) -> PhysicalState:
        cube_pos = self.data.geom_xpos[self.cube_gid].copy()
        cube_rot = self.data.geom_xmat[self.cube_gid].reshape(3, 3)
        corners, footprint = cube_corners_and_footprint(cube_pos, cube_rot, self.cube_half, self.goal.up)
        margin = self.goal.footprint_margin(footprint)
        overhang = max(0.0, -margin)
        clearance = float(np.min((corners - self.goal.center) @ self.goal.up))
        goal_xy_dist = float(np.linalg.norm(cube_pos[:2] - self.goal.center[:2]))
        pinch_xyz, _, _, _ = self.kin.fk(self.data.qpos[:5])
        _, _, gap_mid_xyz, jaw_opening = self.kin.jaw_pads(self.data.qpos[:6])
        jaw = float(self.data.qpos[5])
        pinch_dist = float(np.linalg.norm(pinch_xyz - cube_pos))
        gap_dist = float(np.linalg.norm(gap_mid_xyz - cube_pos))
        fixed_c, moving_c, floor_c, robot_c, top_press, floor_col = self._get_contacts(cube_pos)
        return PhysicalState(
            time=float(sim_time),
            cube_xyz=cube_pos,
            cube_half_z=float(self.cube_half[2]),
            cube_radius_xy=float(np.linalg.norm(self.cube_half[:2])),
            pinch_xyz=pinch_xyz,
            pinch_dist=pinch_dist,
            gap_mid_xyz=gap_mid_xyz,
            gap_dist=gap_dist,
            jaw_opening=jaw_opening,
            clearance=clearance,
            overhang=overhang,
            margin=margin,
            goal_xy_dist=goal_xy_dist,
            fixed_contact=fixed_c,
            moving_contact=moving_c,
            floor_contact=floor_c,
            robot_contact=robot_c,
            top_press=top_press,
            floor_collision=floor_col,
            jaw_angle=jaw,
        )

    def _measure_cube_xy(self) -> np.ndarray:
        if self.vision_mode == "rgb":
            if self.step_count % self.ep_cam_stride == 0 or self.step_count == 0:
                rgb = self.render(camera="top_view")
                det = self.rgb_detector.detect(rgb)
                if det.valid:
                    self.last_valid_xy = det.xy_m.copy()
            self.xy_history.append(self.last_valid_xy.copy())
            idx = max(0, len(self.xy_history) - 1 - self.ep_obs_delay)
            return self.xy_history[idx].copy()

        # exact_xy mode (with optional realistic slow-Jetson camera DR)
        if self.step_count > 0 and (self.step_count % self.ep_cam_stride != 0):
            xy = self.last_valid_xy.copy()
        elif self.occlusion_prob > 0.0 and self.np_random.random() < self.occlusion_prob:
            xy = self.last_valid_xy.copy()
        else:
            cube_pos = self.data.geom_xpos[self.cube_gid].copy()
            xy = cube_pos[:2].copy()
            if self.parallax_scale > 0.0:
                cam_pos = self.cam_model.origin
                dz = max(0.0, (cube_pos[2] + float(self.cube_half[2])) - self.cube_top_z)
                if dz > 1e-5 and cam_pos[2] > cube_pos[2] + 0.05:
                    t_ratio = (cam_pos[2] - self.cube_top_z) / (cam_pos[2] - (cube_pos[2] + float(self.cube_half[2])))
                    proj_xy = cam_pos[:2] + (cube_pos[:2] - cam_pos[:2]) * t_ratio
                    xy = xy + self.parallax_scale * (proj_xy - xy)
            if self.xy_noise_std_m > 0.0:
                xy = xy + self.np_random.normal(0.0, self.xy_noise_std_m, size=2)
            self.last_valid_xy = xy.copy()
        self.xy_history.append(xy)
        idx = max(0, len(self.xy_history) - 1 - self.ep_obs_delay)
        return self.xy_history[idx].copy()

    def _build_actor_obs(self) -> np.ndarray:
        q = self.data.qpos[:6].copy()
        if self.q_noise_std_rad > 0.0:
            q = np.clip(q + self.np_random.normal(0.0, self.q_noise_std_rad, size=6), self.q_low, self.q_high)
        qd = self.data.qvel[:6]
        q_norm = self._norm_q(q)
        qd_norm = np.clip(qd / np.maximum(self.base_max_vel, 0.1), -3.0, 3.0)
        q_err_norm = np.clip((self.q_target - q) / 0.15, -2.0, 2.0)

        ee_xyz, ee_app, ee_cls, _ = self.kin.fk(q[:5])
        ee_tgt_xyz, _, _, _ = self.kin.fk(self.q_target[:5])
        ee_norm = 2.0 * (ee_xyz - self.ee_ws_low) / (self.ee_ws_high - self.ee_ws_low) - 1.0
        ee_err_norm = np.clip((ee_tgt_xyz - ee_xyz) / 0.03, -2.0, 2.0)

        _, _, gap_mid_xyz, _ = self.kin.jaw_pads(q)
        cube_xy = self._measure_cube_xy()
        cube_xy_norm = (cube_xy - self.xy_center) / self.xy_half
        cube_rel_ee_xy = (cube_xy - ee_xyz[:2]) / 0.15
        cube_rel_gap_xy = (cube_xy - gap_mid_xyz[:2]) / 0.15
        goal_rel_ee_xyz = (self.goal.center - ee_xyz) / 0.20
        goal_rel_cube_xy = (self.goal.center[:2] - cube_xy) / 0.20
        w_g = float(np.min(self.goal.half_width))
        cube_goal_prox = np.array(
            [np.exp(-float(np.linalg.norm(self.goal.center[:2] - cube_xy)) / w_g)],
            dtype=np.float64,
        )
        raw_margin = float(np.min(self.goal.half_width - np.abs(cube_xy - self.goal.center[:2])))
        cube_goal_margin = np.array([np.clip(raw_margin / w_g, -2.0, 1.0)], dtype=np.float64)
        obs = np.concatenate(
            [
                q_norm,           # 6
                qd_norm,          # 6
                q_err_norm,       # 6
                ee_norm,          # 3
                ee_app,           # 3
                ee_cls,           # 3
                ee_err_norm,      # 3
                cube_xy_norm,     # 2
                cube_rel_ee_xy,   # 2
                cube_rel_gap_xy,  # 2 (exact 6-joint robot.xml FK open-jaw midpoint error)
                goal_rel_ee_xyz,  # 3
                goal_rel_cube_xy, # 2
                cube_goal_prox,   # 1
                cube_goal_margin, # 1 (signed normalized margin inside goal from top camera!)
                self.prev_action, # 5 or 6
            ]
        ).astype(np.float32)
        return np.clip(obs, -5.0, 5.0)

    def _build_privileged_obs(self) -> np.ndarray:
        s = self.last_state
        assert s is not None
        hold_frac = float(np.clip(self.metrics.hold_elapsed / max(self.metrics.hold_s, 1e-6), 0.0, 1.0))
        priv = np.array(
            [
                (s.cube_xyz[2] - self.floor_z) / 0.08,
                np.clip(s.clearance / 0.05, -0.5, 2.0),
                np.clip(s.overhang / 0.05, 0.0, 3.0),
                np.clip(s.margin / 0.025, -3.0, 1.5),
                np.clip(s.pinch_dist / 0.15, 0.0, 3.0),
                np.clip(s.gap_dist / 0.15, 0.0, 3.0),
                np.clip((s.gap_mid_xyz[2] - s.cube_xyz[2]) / 0.08, -2.0, 2.0),
                1.0 if s.fixed_contact else 0.0,
                1.0 if s.moving_contact else 0.0,
                1.0 if s.floor_contact else 0.0,
                1.0 if s.robot_contact else 0.0,
                1.0 if self.metrics.has_valid_lift else 0.0,
                1.0 if self.metrics.set_down else 0.0,
                hold_frac,
            ],
            dtype=np.float32,
        )
        return np.clip(priv, -5.0, 5.0)

    def _build_obs(self) -> np.ndarray | dict[str, np.ndarray]:
        actor = self._build_actor_obs()
        if self.obs_mode == "flat":
            return actor
        priv = self._build_privileged_obs()
        critic = np.concatenate([actor, priv]).astype(np.float32)
        return {"actor": actor, "critic": critic}

    def _sample_placement(self, options: dict[str, Any] | None) -> tuple[float, float, float]:
        x_lo, x_hi = self.task_cfg["spawn_x_m"]
        y_lo, y_hi = self.task_cfg["spawn_y_m"]
        yaw_lo, yaw_hi = self.task_cfg["spawn_yaw_rad"]
        if options is not None and "placement" in options:
            x, y, yaw = map(float, options["placement"])
            if not (x_lo - 1e-9 <= x <= x_hi + 1e-9 and y_lo - 1e-9 <= y <= y_hi + 1e-9 and yaw_lo - 1e-9 <= yaw <= yaw_hi + 1e-9):
                raise ValueError("Requested placement outside official task bounds")
            return x, y, yaw
        s = self.curriculum_scale
        xc = 0.5 * (x_lo + x_hi)
        yc = 0.5 * (y_lo + y_hi)
        x = float(self.np_random.uniform(xc - s * (xc - x_lo), xc + s * (x_hi - xc)))
        y = float(self.np_random.uniform(yc - s * (yc - y_lo), yc + s * (y_hi - yc)))
        yaw = float(self.np_random.uniform(s * yaw_lo, s * yaw_hi))
        return x, y, yaw

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Per-episode slow-Jetson delay & camera update rate sampling
        self.ep_obs_delay = (
            int(self.np_random.integers(self.obs_delay_steps, self.obs_delay_max + 1))
            if self.obs_delay_max > self.obs_delay_steps
            else self.obs_delay_steps
        )
        self.ep_cam_stride = (
            int(self.np_random.integers(1, self.camera_stride_max + 1))
            if self.camera_stride_max > 1
            else 1
        )

        # Optional domain randomization (friction, mass, servo speed)
        if self.domain_rand:
            f_scale = float(self.np_random.uniform(0.75, 1.25))
            self.model.geom_friction[self.cube_gid] = self.base_cube_friction * np.array([f_scale, 1.0, 1.0])
            self.model.body_mass[self.cube_bid] = self.base_cube_mass * float(self.np_random.uniform(0.85, 1.20))
            self.max_vel = self.base_max_vel * self.np_random.uniform(0.85, 1.15, size=6)
        else:
            self.model.geom_friction[self.cube_gid] = self.base_cube_friction
            self.model.body_mass[self.cube_bid] = self.base_cube_mass
            self.max_vel = self.base_max_vel.copy()

        x, y, yaw = self._sample_placement(options)
        self.initial_placement = {"x": x, "y": y, "yaw": yaw}

        use_reverse = (
            self.reverse_prob > 0.0
            and (options is None or "placement" not in options)
            and float(self.np_random.random()) < self.reverse_prob
        )
        if use_reverse and self._try_reverse_reset(x, y, yaw):
            return self._build_obs(), self._build_info(False, None, {})

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = self.ready_q
        self.data.qvel[:6] = 0.0
        self.data.qpos[6:13] = [
            x, y, self.floor_z + float(self.cube_half[2]) + 0.0003,
            np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0),
        ]
        self.data.ctrl[:] = self.ready_q
        for _ in range(80):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.q_cmd = self.data.qpos[:6].copy()
        self.q_target = self.q_cmd.copy()
        ee_xyz, ee_app, _, _ = self.kin.fk(self.q_cmd[:5])
        self.ee_cmd = ee_xyz.copy()
        self.pitch_cmd = float(np.clip(np.arcsin(np.clip(-ee_app[2], -1.0, 1.0)), self.ee_pitch_low, self.ee_pitch_high))
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)
        init_xy = self.data.geom_xpos[self.cube_gid, :2].copy()
        self.last_valid_xy = init_xy.copy()
        self.xy_history = [init_xy.copy()]

        self.metrics.reset(initial_cube_xy=init_xy)
        self.step_count = 0
        self.drop_count = 0
        self.floor_collision_steps = 0
        self.last_ik_err = 0.0
        self.last_state = self._snapshot(0.0)
        if not self.last_state.floor_contact or self.last_state.robot_contact or self.last_state.floor_collision:
            raise RuntimeError(f"Invalid initial placement: {self.initial_placement}")
        self.prev_phi = compute_potential(self.last_state, self.goal, False, False, False)
        return self._build_obs(), self._build_info(False, None, {})

    def _try_reverse_reset(self, start_x: float, start_y: float, yaw: float) -> bool:
        """Training-only reverse curriculum: start mid-carry, high over goal, or landed inside goal."""
        mujoco.mj_resetData(self.model, self.data)
        gx, gy = float(self.goal.center[0]), float(self.goal.center[1])
        r_u = float(self.np_random.random())
        if self.reverse_mode == "release" or (self.reverse_mode == "mix" and r_u < 0.25):
            tx = gx + float(self.np_random.uniform(-0.008, 0.008))
            ty = gy + float(self.np_random.uniform(-0.008, 0.008))
            tz = max(self.floor_z + float(self.cube_half[2]) + 0.0035, float(self.ee_ws_low[2]) + 0.0005)
            is_landed_start = True
        elif self.reverse_mode == "mix" and r_u < 0.60:
            tx = gx + float(self.np_random.uniform(-0.014, 0.014))
            ty = gy + float(self.np_random.uniform(-0.014, 0.014))
            tz = self.floor_z + float(self.cube_half[2]) + float(self.np_random.uniform(0.022, 0.045))
            is_landed_start = False
        else:
            alpha = float(self.np_random.uniform(0.10, 0.90))
            tx = (1.0 - alpha) * start_x + alpha * gx
            ty = (1.0 - alpha) * start_y + alpha * gy
            tz = self.floor_z + float(self.cube_half[2]) + float(self.np_random.uniform(0.028, 0.048))
            is_landed_start = False

        pitch = float(self.np_random.uniform(np.deg2rad(35.0), np.deg2rad(44.0)))
        q_seed = np.array([0.0, 0.35, 0.45, -0.15, -1.52], dtype=np.float64)
        q5, err = self.kin.solve_ik(np.array([tx, ty, tz]), pitch, q_seed, max_iters=30)
        if err > 0.005:
            return False

        self.data.qpos[:5] = q5
        self.data.qpos[5] = 0.145
        self.data.qvel[:6] = 0.0
        pinch_xyz, _, _, _ = self.kin.fk(q5)
        cube_z_init = self.floor_z + float(self.cube_half[2]) + 0.0003 if is_landed_start else pinch_xyz[2]
        self.data.qpos[6:13] = [
            pinch_xyz[0], pinch_xyz[1], cube_z_init,
            np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0),
        ]
        self.data.ctrl[:5] = q5
        self.data.ctrl[5] = 0.08 if is_landed_start else GRIP_LOW_RAD
        for _ in range(35):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)

        st = self._snapshot(0.0)
        if is_landed_start:
            if not (st.floor_contact and st.overhang <= 1e-6 and (not st.floor_collision)):
                return False
        else:
            if not (st.fixed_contact and st.moving_contact and (not st.floor_contact) and st.clearance >= 0.015 and (not st.floor_collision)):
                return False

        self.q_cmd = self.data.qpos[:6].copy()
        self.q_target = self.data.ctrl[:6].copy()
        ee_xyz, ee_app, _, _ = self.kin.fk(self.q_cmd[:5])
        self.ee_cmd = ee_xyz.copy()
        self.pitch_cmd = float(np.clip(np.arcsin(np.clip(-ee_app[2], -1.0, 1.0)), self.ee_pitch_low, self.ee_pitch_high))
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)
        self.last_valid_xy = self.data.geom_xpos[self.cube_gid, :2].copy()
        self.xy_history = [self.last_valid_xy.copy()]

        self.metrics.reset(initial_cube_xy=np.array([start_x, start_y], dtype=np.float64))
        self.metrics.grasp_since = -0.1
        self.metrics.has_valid_lift = True
        self.metrics.had_any_valid_lift = True
        self.metrics.first_lift_disp = 0.0
        self.metrics.floor_drag_dist = 0.0
        self.metrics.set_down = bool(is_landed_start)
        self.metrics.lift_origin_xy = np.array([start_x, start_y], dtype=np.float64)
        self.metrics.lift_origin_overhang = 0.05
        self.metrics.max_lift_clearance = 0.040 if is_landed_start else max(0.035, st.clearance)
        self.metrics.rewarded.update(("grasp", "clean_grasp", "lift", "clear_lift"))
        self.metrics.last_clearance = st.clearance
        self.step_count = 0
        self.drop_count = 0
        self.floor_collision_steps = 0
        self.last_ik_err = 0.0
        self.last_state = st
        self.prev_phi = compute_potential(st, self.goal, self.metrics.has_valid_lift, self.metrics.set_down, False, max_lift_clearance=self.metrics.max_lift_clearance)
        return True

    def _action_to_joint_target(self, action: np.ndarray) -> np.ndarray:
        grip_target = float(GRIP_LOW_RAD + 0.5 * (action[-1] + 1.0) * (GRIP_HIGH_RAD - GRIP_LOW_RAD))
        if self.action_mode == "ee_delta":
            ee_act, _, _, _ = self.kin.fk(self.data.qpos[:5])
            self.ee_cmd = np.clip(self.ee_cmd, ee_act - self.ee_max_lead, ee_act + self.ee_max_lead)
            self.ee_cmd = np.clip(self.ee_cmd + action[:3] * self.ee_delta_xyz, self.ee_ws_low, self.ee_ws_high)
            self.pitch_cmd = float(
                np.clip(self.pitch_cmd + action[3] * self.ee_delta_pitch, self.ee_pitch_low, self.ee_pitch_high)
            )
            q5_target, ik_err = self.kin.solve_ik(self.ee_cmd, self.pitch_cmd, self.q_cmd[:5], max_iters=10)
            self.last_ik_err = ik_err
            return np.r_[q5_target, grip_target]
        else:
            q_act = self.data.qpos[:5]
            q_base = np.clip(self.q_target[:5], q_act - self.joint_max_lead, q_act + self.joint_max_lead)
            q5_target = np.clip(q_base + action[:5] * self.joint_delta[:5], self.q_low[:5], self.q_high[:5])
            return np.r_[q5_target, grip_target]

    def step(self, action: np.ndarray):
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.q_target = self._action_to_joint_target(act)
        before = self.last_state

        agg = {"first_grasp": False, "first_clean_grasp": False, "first_lift": False, "first_clear_lift": False, "first_release": False, "drop": False, "success": False, "hold_progress_s": 0.0}
        any_floor_col = False
        max_step_delta = self.max_vel * self.dt

        for sub in range(1, self.frame_skip + 1):
            self.q_cmd = self.q_cmd + np.clip(self.q_target - self.q_cmd, -max_step_delta, max_step_delta)
            self.data.ctrl[:] = self.q_cmd
            mujoco.mj_step(self.model, self.data)
            if sub % self.check_stride == 0 or sub == self.frame_skip:
                st = self._snapshot(float(self.data.time))
                ev = self.metrics.update(st)
                any_floor_col |= st.floor_collision
                agg["first_grasp"] |= ev.first_grasp
                agg["first_clean_grasp"] |= ev.first_clean_grasp
                agg["first_lift"] |= ev.first_lift
                agg["first_clear_lift"] |= ev.first_clear_lift
                agg["first_release"] |= ev.first_release
                agg["drop"] |= ev.drop
                agg["success"] |= ev.success
                agg["hold_progress_s"] += ev.hold_progress_s
                self.last_state = st
                if ev.success:
                    break

        self.step_count += 1
        events = StepEvents(**agg)
        self.drop_count += int(events.drop)
        self.floor_collision_steps += int(any_floor_col)

        reward, terms, self.prev_phi = compute_reward(
            before,
            self.last_state,
            self.goal,
            self.metrics,
            events,
            self.prev_action,
            act,
            self.prev_phi,
            floor_collision_pen=self.floor_collision_pen,
            ungrasped_slide_weight=self.ungrasped_slide_weight,
        )
        self.prev_action = act.copy()

        cube = self.last_state.cube_xyz
        cube_lost = bool(
            (not np.isfinite(cube).all())
            or cube[2] < self.floor_z - 0.03
            or abs(cube[1]) > 0.25
            or cube[0] < 0.05
            or cube[0] > 0.55
        )
        terminated = bool(events.success or cube_lost)
        truncated = bool((self.step_count >= self.max_steps or self.data.time >= self.duration_s - 1e-9) and not terminated)
        reason = "success" if events.success else "cube_out" if cube_lost else "timeout" if truncated else None
        return self._build_obs(), reward, terminated, truncated, self._build_info(events.success, reason, terms)

    def _build_info(self, success: bool, reason: str | None, terms: dict[str, float]) -> dict[str, Any]:
        s = self.last_state
        return {
            "is_success": bool(success),
            "stage": self.metrics.stage,
            "reason": reason,
            "elapsed_s": float(self.data.time),
            "initial": self.initial_placement.copy(),
            "cube_xyz": s.cube_xyz.copy() if s is not None else np.zeros(3),
            "clearance_m": float(s.clearance) if s is not None else 0.0,
            "overhang_m": float(s.overhang) if s is not None else 0.0,
            "hold_elapsed_s": float(self.metrics.hold_elapsed),
            "hold_min_margin_m": self.metrics.hold_min_margin,
            "max_carry_dist_m": float(self.metrics.max_carry_dist),
            "floor_drag_mm": float(self.metrics.floor_drag_dist * 1000.0),
            "first_lift_disp_mm": None if self.metrics.first_lift_disp is None else float(self.metrics.first_lift_disp * 1000.0),
            "drops": int(self.drop_count),
            "floor_collisions": int(self.floor_collision_steps),
            "ik_err_m": float(self.last_ik_err),
            "reward_terms": terms,
        }

    def render(self, camera: str = "top_view", width: int = 640, height: int = 480) -> np.ndarray:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
