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

from collections import deque

from pathlib import Path
import os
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
# 실물 맞춤 이어 학습 실험 (환경 변수로 켬; 학습 병렬 환경에도 그대로 전달됨)
#   REALFT_PLAY=1: 12-08 실물 로그(dd2, ddd3)에서 잰 관절 정지 마찰에 맞춰 유격 범위를 넓힘 (어깨 회전 돌파 오차 중앙 0.021 rad)
#   REALFT_OCC=1 : 집게가 큐브 위·주변에 있으면 위 카메라가 큐브를 가려 위치를 갱신하지 못함 (쥔 동안은 실행기가 집게 FK로 추적하므로 제외)
REALFT_PLAY = bool(int(os.environ.get("REALFT_PLAY", "0")))
# FOLD_P: 확률 FOLD_P로 팔을 완전히 접은 자세에서 시작한다 (조교 답변 12-10 Q1·Q2: 접은 자세에서 정책이 직접 펴면 정성평가가 가장 좋음).
# 접힌 자세는 실물 시작 자세 근처에서 무작위 (pan, lift, elbow, wrist_flex, roll, gripper). 집게는 닫힌 상태(빈 집게, Q2 허용)
FOLD_P = float(os.environ.get("FOLD_P", "0"))
OBS_NORM_ORIG = os.environ.get("OBS_NORM_ORIG", "0") == "1"
FOLD_INIT_PITCH = float(os.environ.get("FOLD_INIT_PITCH", "0"))
JOINT_SYNC = os.environ.get("JOINT_SYNC", "0") == "1"  # 팔 관절 속도 제한을 관절별이 아니라 같은 비율로 (실행기 manifest joint_sync와 같음)
JOINT_SYNC_LIFT_BELOW = float(os.environ.get("JOINT_SYNC_LIFT_BELOW", "9"))  # 명령 shoulder_lift가 이 값보다 작을 때만 (접힌 구간) 동기화
EE_NEAR_BASE_X_M = float(os.environ.get("EE_NEAR_BASE_X_M", "0.240"))
EE_NEAR_BASE_Z_SLOPE = float(os.environ.get("EE_NEAR_BASE_Z_SLOPE", "0"))
EE_NEAR_BASE_Z_MAX_M = float(os.environ.get("EE_NEAR_BASE_Z_MAX_M", "0.070"))
OBS_Q_LOW_ORIG = np.array([-0.55, -0.75, -0.45, -1.30, 1.04, 0.02])
OBS_Q_HIGH_ORIG = np.array([0.55, 1.10, 1.50, 0.45, 2.19, 0.72])
OBS_EE_LOW_ORIG = np.array([0.210, -0.110, 0.0095])
FOLD_LOW = np.array([-0.03, -1.74, 1.38, 0.95, 1.55, 0.02])
FOLD_HIGH = np.array([0.03, -1.60, 1.58, 1.35, 1.70, 0.30])  # 집게: 12-10 실물 접힌 자세 0.20 rad(시뮬 기준)까지 포함
# 시험용: 접힌 자세 시작 집게 범위 덮어쓰기 (실물 ddd4 접힌 자세 집게 읽음값 0.20~0.34)
if os.environ.get("FOLD_GRIP_RANGE"):
    _g = [float(v) for v in os.environ["FOLD_GRIP_RANGE"].split(",")]
    FOLD_LOW = FOLD_LOW.copy(); FOLD_HIGH = FOLD_HIGH.copy(); FOLD_LOW[5], FOLD_HIGH[5] = _g[0], _g[1]
REALFT_OCC = bool(int(os.environ.get("REALFT_OCC", "0")))
REALFT_OCC_P = float(os.environ.get("REALFT_OCC_P", "0.85"))
REALFT_OCC_R_M = float(os.environ.get("REALFT_OCC_R_M", "0.028"))
# REALFT_MIX_P < 1: 에피소드마다 이 확률로만 실물 유격·가림을 켠다 (나머지는 원래 조건; 시뮬 공식 시드 성능 유지용).
# 1이면 난수를 더 뽑지 않으므로 같은 시드의 평가 결과가 예전과 같다.
REALFT_MIX_P = float(os.environ.get("REALFT_MIX_P", "1.0"))
# 실행기 상수 대신 보상으로 배우게 하는 감점 (12-09):
#  REALFT_ZPEN_W: 집게(EE) 실제 높이가 REALFT_ZPEN_M을 넘으면 1 cm당 이 값만큼 매 스텝 감점 (실행기 EE 명령 높이 상한 90 mm 대체)
#  REALFT_GRIPPEN_W: 큐브를 양쪽 턱으로 쥔 동안 (실제 턱 - 집게 명령)이 REALFT_GRIP_SQ_RAD를 넘으면 0.05 rad당 이 값만큼 감점
#                    (실행기 집게 조임 제한 0.09 rad 대체: 모서리를 물어 턱이 멈춘 채 계속 조이면 실물 서보 과부하)
REALFT_ZPEN_W = float(os.environ.get("REALFT_ZPEN_W", "0"))
REALFT_ZPEN_M = float(os.environ.get("REALFT_ZPEN_M", "0.090"))
REALFT_GRIPPEN_W = float(os.environ.get("REALFT_GRIPPEN_W", "0"))
REALFT_GRIP_SQ_RAD = float(os.environ.get("REALFT_GRIP_SQ_RAD", "0.09"))
# EE 명령 높이 범위 상한 (학습·실물 공통 행동 범위로 쓰기 위한 시험, 0이면 끔). 관측 정규화는 ee_ws 그대로
EE_CMD_Z_MAX_M = float(os.environ.get("EE_CMD_Z_MAX_M", "0"))
# 쥔 동안 집게 조임 범위 (실행기 GRIP_SQUEEZE_MAX_RAD와 같은 방식, 0이면 끔): 양쪽 턱이 큐브에 닿아 있으면 이번 스텝에
# 보내는 집게 명령을 (스텝 시작 때 실제 턱 각도 - 이 값) 아래로 내리지 않는다. 정책 내부 명령(q_target, 관측)은 그대로
GRIP_SQ_CAP_RAD = float(os.environ.get("GRIP_SQ_CAP_RAD", "0"))
# 놓기 단계 감점 (범위 초과 감점 유형): 목표 안에 내려놓은 뒤(set_down) 집게를 다시 닫으면 감점, 내려놓은 자리에서 큐브가
# REALFT_RELSHIFT_FREE_M보다 더 밀리면 밀린 만큼 감점 (현실 조건 실패 8개 중 7개가 놓다가 다시 쥐거나 밀어서 생김)
# GRIP_SQ_CAP_ALWAYS=1: 쥐었는지와 관계없이 항상 같은 조임 하한을 적용 (상태 조건 없는 고정 한계)
GRIP_SQ_CAP_ALWAYS = bool(int(os.environ.get("GRIP_SQ_CAP_ALWAYS", "0")))
# 성공 뒤 계속 (REALFT_POST_S > 0): 성공해도 회차를 바로 끝내지 않고 REALFT_POST_S초 더 돌린다. 그동안은 원래 보상 대신
# 큐브가 목표 안에 있고 로봇이 닿지 않으면 +KEEP, 로봇이 큐브에 닿으면 -TOUCH, 큐브가 목표를 벗어나면 -LOST 후 종료 (사건 기준 감점)
REALFT_POST_S = float(os.environ.get("REALFT_POST_S", "0"))
REALFT_POST_KEEP_W = float(os.environ.get("REALFT_POST_KEEP_W", "0.05"))
REALFT_POST_TOUCH_W = float(os.environ.get("REALFT_POST_TOUCH_W", "0.5"))
REALFT_POST_LOST_PEN = float(os.environ.get("REALFT_POST_LOST_PEN", "10.0"))
REALFT_RELPEN_W = float(os.environ.get("REALFT_RELPEN_W", "0"))
REALFT_RELSHIFT_W = float(os.environ.get("REALFT_RELSHIFT_W", "0"))
REALFT_RELSHIFT_FREE_M = float(os.environ.get("REALFT_RELSHIFT_FREE_M", "0.003"))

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
        dr_level: int = 2,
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
        # 1 = contact/friction/mass/speed DR only, 2 = + Lab 410 servo (delay/backlash/sag), board pose, encoder offset
        self.dr_level = int(dr_level)
        self.dr_scale = 1.0   # 0..1 curriculum on the level-2 magnitudes (set_dr_scale from the training callback)
        self.floor_collision_pen = float(floor_collision_pen)
        self.ungrasped_slide_weight = float(ungrasped_slide_weight)
        self.render_mode = render_mode

        # Load official MuJoCo scene
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "models/pick_place_scene.xml"))
        self.data = mujoco.MjData(self.model)
        self.base_cube_friction = self.model.geom_friction[self.model.geom(self.task_cfg["cube_geom"]).id].copy()
        self.base_cube_mass = float(self.model.body_mass[self.model.body(self.task_cfg["cube_body"]).id])
        _cube_gid = self.model.geom(self.task_cfg["cube_geom"]).id
        self.base_cube_solref = self.model.geom_solref[_cube_gid].copy()
        self.base_cube_solimp = self.model.geom_solimp[_cube_gid].copy()
        self.base_cube_priority = int(self.model.geom_priority[_cube_gid])
        # Servo realism DR (measured on the real arm in week10 real-vs-sim trials, results/trial_20261103_*.csv):
        #   * steady-state joint error (real - target): pan ~-8, lift ~+25, elbow up to +42, wrist_flex ~+16 mrad
        #   * command response delay: real 0.16-0.28 s vs sim 0.02 s
        self.base_act_bias0 = self.model.actuator_biasprm[:6, 0].copy()
        self.act_kp = self.model.actuator_gainprm[:6, 0].copy()
        self.act_delay_steps = 0
        self._cmd_queue: deque = deque()
        # Lab 410 measurements (lab410_shared_data, 2026-12-08):
        #   * direction-dependent final error ~+-0.01 rad on pan/roll/gripper -> servo deadband/backlash model
        #   * gripper encoder reads +0.15 rad vs sim (handled on Jetson); residual offset randomized below
        #   * real base vs checkerboard: ~-4..-4.5 deg yaw, X +6..11 mm, Y -18..-28 mm -> board-pose DR
        self.backlash = np.zeros(6, dtype=np.float64)
        self._play_out = np.zeros(6, dtype=np.float64)
        self.q_obs_bias = np.zeros(6, dtype=np.float64)
        self.board_rand_prob = 0.8 if (bool(domain_rand) and self.dr_level >= 2) else 0.0
        self.board_dyaw = 0.0
        self.board_t = np.zeros(2, dtype=np.float64)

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
        # OBS_NORM_ORIG=1: 관측 정규화만 원래(v11 모델, 준비 자세 시작) 관절·작업 공간 범위로 한다. 넓힌 범위는 동작 제한에만 쓴다.
        # v11 모델(zpp7)을 접힌 자세 시작으로 이어 학습할 때 같은 자세가 같은 관측 숫자로 보이게 한다.
        if OBS_NORM_ORIG:
            self.obs_q_low, self.obs_q_high = OBS_Q_LOW_ORIG.copy(), OBS_Q_HIGH_ORIG.copy()
            self.obs_ee_low = OBS_EE_LOW_ORIG.copy()
        else:
            self.obs_q_low, self.obs_q_high = self.q_low.copy(), self.q_high.copy()
            self.obs_ee_low = self.ee_ws_low.copy()
        self.xy_center = 0.5 * (self.obs_ee_low[:2] + self.ee_ws_high[:2])
        self.xy_half = 0.5 * (self.ee_ws_high[:2] - self.obs_ee_low[:2])
        self.ee_pitch_low = float(os.environ.get("EE_PITCH_LOW_RAD", "0") or 0) or float(self.ctrl_cfg["ee_pitch_low_rad"])  # 시험용: 정책 집게 각도 하한
        self.ee_pitch_high = float(os.environ.get("EE_PITCH_HIGH_RAD", "0") or 0) or float(self.ctrl_cfg["ee_pitch_high_rad"])  # 접힌 자세 실험: 정책 집게 각도 상한만 원래 값(0.88)으로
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
        self.goal_sid = goal_sid
        self.base_goal = self.goal
        self.base_goal_site_pos = self.model.site_pos[goal_sid].copy()
        self.base_goal_site_quat = self.model.site_quat[goal_sid].copy()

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

    def set_dr_scale(self, scale: float) -> None:
        self.dr_scale = float(np.clip(scale, 0.0, 1.0))

    def set_curriculum_scale(self, scale: float) -> None:
        self.curriculum_scale = float(np.clip(scale, 0.0, 1.0))

    def _norm_q(self, q: np.ndarray) -> np.ndarray:
        return 2.0 * (q - self.obs_q_low) / (self.obs_q_high - self.obs_q_low) - 1.0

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
        elif REALFT_OCC and getattr(self, "_ep_realft", True) and self._gripper_occludes_cube() and self.np_random.random() < REALFT_OCC_P:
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

    def _gripper_occludes_cube(self) -> bool:
        """위 카메라에서 집게가 큐브를 가리는지 (턱 사이 중점을 큐브 윗면 높이로 카메라 시선을 따라 내린 점이 큐브 중심 근처).
        두 턱이 모두 큐브에 닿아 쥔 상태면 실물 실행기가 집게 FK로 추적하므로 가림으로 보지 않는다."""
        s = self.last_state
        if s is None:
            return False
        if bool(s.fixed_contact and s.moving_contact):
            return False
        _, _, gm, _ = self.kin.jaw_pads(self.data.qpos[:6])
        c = self.data.geom_xpos[self.cube_gid]
        top = float(c[2] + self.cube_half[2])
        if float(gm[2]) > top + 0.12:
            return False
        cam = self.cam_model.origin
        t = (cam[2] - top) / max(float(cam[2] - gm[2]), 1e-3)
        p = cam[:2] + (gm[:2] - cam[:2]) * t
        return bool(np.linalg.norm(p - c[:2]) < REALFT_OCC_R_M)

    def _build_actor_obs(self) -> np.ndarray:
        q = self.data.qpos[:6].copy() + self.q_obs_bias
        if self.q_noise_std_rad > 0.0:
            q = q + self.np_random.normal(0.0, self.q_noise_std_rad, size=6)
        if self.q_noise_std_rad > 0.0 or self.domain_rand:
            q = np.clip(q, self.q_low, self.q_high)
        qd = self.data.qvel[:6]
        q_norm = self._norm_q(q)
        qd_norm = np.clip(qd / np.maximum(self.base_max_vel, 0.1), -3.0, 3.0)
        q_err_norm = np.clip((self.q_target - q) / 0.15, -2.0, 2.0)

        ee_xyz, ee_app, ee_cls, _ = self.kin.fk(q[:5])
        ee_tgt_xyz, _, _, _ = self.kin.fk(self.q_target[:5])
        ee_norm = 2.0 * (ee_xyz - self.obs_ee_low) / (self.ee_ws_high - self.obs_ee_low) - 1.0
        ee_err_norm = np.clip((ee_tgt_xyz - ee_xyz) / 0.03, -2.0, 2.0)

        _, _, gap_mid_xyz, _ = self.kin.jaw_pads(q)
        cube_xy = self._measure_cube_xy()
        cube_xy_norm = (cube_xy - self.xy_center) / self.xy_half
        cube_rel_ee_xy = (cube_xy - ee_xyz[:2]) / 0.15
        cube_rel_gap_xy = (cube_xy - gap_mid_xyz[:2]) / 0.15
        # 12-11 실험: 정책 관측에만 쓰는 목표 (GOAL_OBS_SHIFT="dx,dy" m 이동, GOAL_OBS_SHRINK_M 여유 계산용 반폭 축소)
        gc_obs = self.goal.center.copy()
        if os.environ.get("GOAL_OBS_SHIFT"):
            gc_obs[:2] += np.array(list(map(float, os.environ["GOAL_OBS_SHIFT"].split(","))))
        hw_obs = self.goal.half_width - float(os.environ.get("GOAL_OBS_SHRINK_M", "0"))
        goal_rel_ee_xyz = (gc_obs - ee_xyz) / 0.20
        goal_rel_cube_xy = (gc_obs[:2] - cube_xy) / 0.20
        w_g = float(np.min(self.goal.half_width))
        cube_goal_prox = np.array(
            [np.exp(-float(np.linalg.norm(gc_obs[:2] - cube_xy)) / w_g)],
            dtype=np.float64,
        )
        raw_margin = float(np.min(hw_obs - np.abs(cube_xy - gc_obs[:2])))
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

    def _apply_board_pose(self) -> None:
        """Per-episode work-board pose relative to the robot base (identity unless domain_rand).

        Lab 410 raw fit (touch_h.json): board yaw ~-3.3..-4 deg vs the robot -> goal (0.390, 0) at robot (396, -28) mm.
        jetson_runner.py removes the yaw with a virtual shoulder_pan offset, so only the residual is randomized here.
        """
        if self.board_rand_prob > 0.0 and float(self.np_random.random()) < self.board_rand_prob:
            # The Jetson runner rotates the board yaw away (virtual pan offset from the hand-eye calibration).
            # Lab 410 after that alignment: goal off by ~(+7, -7) mm, per-point residual <= 3.7 mm.
            k = self.dr_scale
            dyaw = k * float(np.deg2rad(self.np_random.uniform(-2.0, 2.0)))
            t = k * np.array([self.np_random.uniform(-0.006, 0.014), self.np_random.uniform(-0.012, 0.008)])
        else:
            dyaw, t = 0.0, np.zeros(2, dtype=np.float64)
        self.set_board_pose(dyaw, t)

    def set_board_pose(self, dyaw: float, t: np.ndarray) -> None:
        self.board_dyaw = float(dyaw)
        self.board_t = np.asarray(t, dtype=np.float64).copy()
        c, s = np.cos(self.board_dyaw), np.sin(self.board_dyaw)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        g0 = self.base_goal
        center = g0.center.copy()
        center[:2] = rz[:2, :2] @ g0.center[:2] + self.board_t
        self.goal = GoalGeometry(center=center, rotation=rz @ g0.rotation, half_width=g0.half_width.copy(), up=g0.up.copy())
        self.model.site_pos[self.goal_sid] = self.base_goal_site_pos
        self.model.site_pos[self.goal_sid, :2] = center[:2]
        q0 = self.base_goal_site_quat
        qz = np.array([np.cos(self.board_dyaw / 2.0), 0.0, 0.0, np.sin(self.board_dyaw / 2.0)])
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, qz, q0)
        self.model.site_quat[self.goal_sid] = quat

    def _board_to_robot(self, x: float, y: float, yaw: float) -> tuple[float, float, float]:
        c, s = np.cos(self.board_dyaw), np.sin(self.board_dyaw)
        return (float(c * x - s * y + self.board_t[0]), float(s * x + c * y + self.board_t[1]), float(yaw + self.board_dyaw))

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
        # SPAWN_Y_RANGE="lo,hi" (작업판 기준 m): 확률 SPAWN_Y_P로 큐브 y를 이 범위에서 뽑는다
        # (12-09 시뮬: -y 가장자리(y < -45 mm)에서 정책이 손목 한계 자세로 올라가 멈추는 약점 집중 학습·평가용)
        yr = os.environ.get("SPAWN_Y_RANGE")
        if yr:
            p_edge = float(os.environ.get("SPAWN_Y_P", "1.0"))
            if p_edge >= 1.0 or float(self.np_random.random()) < p_edge:
                lo_e, hi_e = map(float, yr.split(","))
                y = float(self.np_random.uniform(lo_e, hi_e))
        # SPAWN_CORNER="xlo,xhi,ylo,yhi" (작업판 기준 m): 확률 SPAWN_CORNER_P로 큐브를 이 구석 상자 안에 둔다
        # (12-10: 오른쪽 먼 구석 x 310~330, y -60~-40 mm에서 모든 모델이 실패하는 약점 집중 학습·평가용)
        cr = os.environ.get("SPAWN_CORNER")
        if cr:
            p_c = float(os.environ.get("SPAWN_CORNER_P", "1.0"))
            if p_c >= 1.0 or float(self.np_random.random()) < p_c:
                cx_lo, cx_hi, cy_lo, cy_hi = map(float, cr.split(","))
                x = float(self.np_random.uniform(cx_lo, cx_hi))
                y = float(self.np_random.uniform(cy_lo, cy_hi))
        return x, y, yaw

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._ep_realft = True if REALFT_MIX_P >= 1.0 else bool(self.np_random.random() < REALFT_MIX_P)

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

        # Optional domain randomization (friction, mass, servo speed, cube contact stiffness)
        if self.domain_rand:
            f_scale = float(self.np_random.uniform(0.75, 1.25))
            self.model.geom_friction[self.cube_gid] = self.base_cube_friction * np.array([f_scale, 1.0, 1.0])
            self.model.body_mass[self.cube_bid] = self.base_cube_mass * float(self.np_random.uniform(0.85, 1.20))
            self.max_vel = self.base_max_vel * self.np_random.uniform(0.85, 1.15, size=6)
            # Contact-stiffness DR: MuJoCo's default soft contact lets the jaws sink ~3 mm into the 11 g cube,
            # so the gripper closes to ~0.04 rad while holding. A real (rigid) cube stalls the gripper at ~0.12 rad.
            # Randomize between the default soft contact and a rigid-like contact so the policy handles both.
            if self.dr_level >= 2:
                # Lab 410 micro_servo_probe.json (+-0.05 rad steps), final error = measured - command:
                #   after + moves / - moves: pan -0.010/+0.008, lift +0.001/+0.032, elbow +0.005/+0.055,
                #   wrist_flex -0.002/+0.016, roll -0.009/+0.011, gripper -0.007/+0.007
                #   -> play (deadband) b ~ [0.007, 0.016, 0.022, 0.009, 0.009, 0.007] + gravity sag s ~ [0, 0.016, 0.028, 0.007, 0, 0]
                bias_low = np.array([-0.004, 0.000, 0.008, -0.004, -0.004, -0.004])
                bias_high = np.array([0.004, 0.028, 0.045, 0.015, 0.004, 0.004])
                k = self.dr_scale
                act_bias = k * self.np_random.uniform(bias_low, bias_high)
                self.model.actuator_biasprm[:6, 0] = self.base_act_bias0 + self.act_kp * act_bias
                if REALFT_PLAY and getattr(self, "_ep_realft", True):
                    # 실물 돌파 오차 중앙값: pan 0.021, lift 0.027~0.030, elbow 0.028~0.033, wrist_flex 0.013~0.014, roll 0.006 rad
                    self.backlash = k * self.np_random.uniform(np.array([0.008, 0.008, 0.010, 0.005, 0.003, 0.002]),
                                                               np.array([0.030, 0.032, 0.036, 0.024, 0.013, 0.010]))
                else:
                    self.backlash = k * self.np_random.uniform(np.array([0.003, 0.005, 0.008, 0.003, 0.003, 0.002]),
                                                               np.array([0.012, 0.025, 0.032, 0.014, 0.013, 0.010]))
                # Command-to-motion delay: Lab 410 motion onset median 0.197 s (0.115-0.272 s); sim alone ~0.02 s
                self.act_delay_steps = int(self.np_random.integers(int(round(k * 0.08 / self.dt)), int(round(k * 0.28 / self.dt)) + 1))
                # Encoder/calibration offset seen by the policy (gripper residual after the +0.15 rad Jetson correction)
                self.q_obs_bias = k * self.np_random.uniform(-1.0, 1.0, size=6) * np.array([0.008, 0.008, 0.008, 0.008, 0.010, 0.030])
            else:
                self.model.actuator_biasprm[:6, 0] = self.base_act_bias0
                self.backlash = np.zeros(6, dtype=np.float64)
                self.act_delay_steps = 0
                self.q_obs_bias = np.zeros(6, dtype=np.float64)
            if float(self.np_random.random()) < 0.6:
                d0 = float(self.np_random.uniform(0.97, 0.99))
                self.model.geom_solref[self.cube_gid] = [float(self.np_random.uniform(0.004, 0.008)), 1.0]
                self.model.geom_solimp[self.cube_gid, :3] = [d0, min(d0 + 0.01, 0.999), 0.0005]
                self.model.geom_priority[self.cube_gid] = 1
            else:
                self.model.geom_solref[self.cube_gid] = self.base_cube_solref
                self.model.geom_solimp[self.cube_gid] = self.base_cube_solimp
                self.model.geom_priority[self.cube_gid] = self.base_cube_priority
        else:
            self.model.geom_friction[self.cube_gid] = self.base_cube_friction
            self.model.body_mass[self.cube_bid] = self.base_cube_mass
            self.max_vel = self.base_max_vel.copy()
            self.model.actuator_biasprm[:6, 0] = self.base_act_bias0
            self.act_delay_steps = 0
            self.backlash = np.zeros(6, dtype=np.float64)
            self.q_obs_bias = np.zeros(6, dtype=np.float64)
            self.model.geom_solref[self.cube_gid] = self.base_cube_solref
            self.model.geom_solimp[self.cube_gid] = self.base_cube_solimp
            self.model.geom_priority[self.cube_gid] = self.base_cube_priority

        self._cmd_queue.clear()
        self._play_out = None
        self._rel_ref_xy = None; self._rel_prev_jaw = None; self._rel_prev_shift = 0.0
        self._post_until = None; self._post_lost = False
        self._apply_board_pose()
        bx, by, byaw = self._sample_placement(options)
        x, y, yaw = self._board_to_robot(bx, by, byaw)
        vty = os.environ.get("VIRT_TARGET_Y")
        self._virt_vr = 0.0
        if vty:
            # 평가 전용: 실행기 [EDGE] 가장자리 가상 회전과 같은 방식 (큐브가 y >= vty로 보이도록 어깨 회전축 중심으로 장면을 돌림)
            P = np.array([0.0388353, 0.0])
            a_c = float(np.arctan2(y - P[1], x - P[0]))
            r_c = float(np.hypot(x - P[0], y - P[1]))
            a_t = float(np.arcsin(np.clip((float(vty) - P[1]) / r_c, -1.0, 1.0)))
            vmax = float(os.environ.get("VIRT_MAX", "0.045"))
            if os.environ.get("VIRT_MAX_FAR") and x >= float(os.environ.get("VIRT_FAR_X", "0.315")):
                vmax = float(os.environ["VIRT_MAX_FAR"])  # 실험: 먼 쪽 큐브만 더 크게 돌림 (실행기에도 같은 규칙이 있어야 함)
            vr = min(max(0.0, a_t - a_c), vmax)
            if vr > 0.0:
                self._virt_vr = vr
                c, s_ = np.cos(vr), np.sin(vr); Rv = np.array([[c, -s_], [s_, c]])
                self.set_board_pose(self.board_dyaw + vr, Rv @ self.board_t - Rv @ P + P)
                x, y, yaw = self._board_to_robot(bx, by, byaw)
        self.initial_placement = {"x": x, "y": y, "yaw": yaw, "board_x": bx, "board_y": by, "board_yaw": byaw,
                                  "board_dyaw": self.board_dyaw, "board_tx": float(self.board_t[0]), "board_ty": float(self.board_t[1])}

        use_reverse = (
            self.reverse_prob > 0.0
            and (options is None or "placement" not in options)
            and float(self.np_random.random()) < self.reverse_prob
        )
        if use_reverse and self._try_reverse_reset(x, y, yaw):
            return self._build_obs(), self._build_info(False, None, {})

        mujoco.mj_resetData(self.model, self.data)
        start_q = self.ready_q.copy()
        self._fold_start = FOLD_P > 0.0 and (FOLD_P >= 1.0 or float(self.np_random.random()) < FOLD_P)
        if self._fold_start:
            for _ in range(50):  # 집게가 작업판에 너무 가까운 접힌 자세는 다시 뽑는다 (시작부터 바닥 충돌로 판정되지 않게)
                start_q = self.np_random.uniform(FOLD_LOW, FOLD_HIGH)
                if float(self.kin.fk(start_q[:5])[0][2]) >= 0.022:
                    break
        self.data.qpos[:6] = start_q
        # VIRT_REAL_READY=1: 실물은 큐브 위치와 상관없이 항상 같은 실제 준비 자세로 편다 (조교 답변 12-10: 큐브 위치에 따라 준비 자세·펴기
        # 경로를 바꾸면 부정행위). 가장자리 가상 회전은 좌표 변환으로만 쓰므로, 정책 좌표의 시작 shoulder_pan = 준비 자세 - 회전각
        start_pan_off = self._virt_vr if os.environ.get("VIRT_REAL_READY", "0") == "1" else 0.0
        self.data.qpos[0] = float(start_q[0]) - start_pan_off
        self.data.qvel[:6] = 0.0
        self.data.qpos[6:13] = [
            x, y, self.floor_z + float(self.cube_half[2]) + 0.0003,
            np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0),
        ]
        self.data.ctrl[:] = start_q
        self.data.ctrl[0] = float(start_q[0]) - start_pan_off
        for _ in range(80):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.q_cmd = self.data.qpos[:6].copy()
        self.q_target = self.q_cmd.copy()
        ee_xyz, ee_app, _, _ = self.kin.fk(self.q_cmd[:5])
        self.ee_cmd = ee_xyz.copy()
        self.pitch_cmd = float(np.clip(np.arcsin(np.clip(-ee_app[2], -1.0, 1.0)), self.ee_pitch_low, self.ee_pitch_high))
        if self._fold_start and FOLD_INIT_PITCH > 0.0:
            # 접힌 자세 시작: 컨트롤러의 집게 각도 명령 출발값을 준비 자세 값으로 둔다 (큐브와 무관한 고정값, 실행기와 같음)
            self.pitch_cmd = float(np.clip(FOLD_INIT_PITCH, self.ee_pitch_low, self.ee_pitch_high))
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
        q_seed = np.array([0.0, 0.35, 0.45, -0.15, float(self.ready_q[4])], dtype=np.float64)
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
            if EE_CMD_Z_MAX_M > 0.0:
                self.ee_cmd[2] = min(float(self.ee_cmd[2]), EE_CMD_Z_MAX_M)
            if EE_NEAR_BASE_Z_SLOPE > 0.0 and float(self.ee_cmd[0]) < EE_NEAR_BASE_X_M:
                # 로봇 바로 앞(시작 구역보다 가까운 곳)에서는 집게 명령 최저 높이를 올린다: 접힌 자세에서 낮은 목표를 주면 IK가 제자리에 묶인다
                z_floor = float(self.ee_ws_low[2]) + EE_NEAR_BASE_Z_SLOPE * (EE_NEAR_BASE_X_M - float(self.ee_cmd[0]))
                self.ee_cmd[2] = max(float(self.ee_cmd[2]), min(z_floor, EE_NEAR_BASE_Z_MAX_M))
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

        grip_floor = None
        if GRIP_SQ_CAP_RAD > 0.0 and before is not None and (GRIP_SQ_CAP_ALWAYS or (before.fixed_contact and before.moving_contact)):
            grip_floor = float(self.data.qpos[5]) - GRIP_SQ_CAP_RAD
        for sub in range(1, self.frame_skip + 1):
            _dq = np.clip(self.q_target - self.q_cmd, -max_step_delta, max_step_delta)
            if JOINT_SYNC and float(self.q_cmd[1]) < JOINT_SYNC_LIFT_BELOW:
                # 팔 관절 5개가 한꺼번에 도착하도록 같은 비율로 줄인다 (관절마다 따로 자르면 접힌 자세에서 펼 때 집게가 150~210 mm까지 솟음)
                _d5 = self.q_target[:5] - self.q_cmd[:5]
                _s = float(np.max(np.abs(_d5) / np.maximum(max_step_delta[:5], 1e-12)))
                _dq[:5] = _d5 / _s if _s > 1.0 else _d5
            self.q_cmd = self.q_cmd + _dq
            q_out = self.q_cmd
            if grip_floor is not None and q_out[5] < grip_floor:
                q_out = self.q_cmd.copy()
                q_out[5] = grip_floor
            # Backlash/deadband as a play operator: the output only follows once the command moves past +-b
            if self._play_out is None:
                self._play_out = q_out.copy()
            self._play_out = np.clip(self._play_out, q_out - self.backlash, q_out + self.backlash)
            self._cmd_queue.append(self._play_out.copy())
            if len(self._cmd_queue) > self.act_delay_steps:
                self.data.ctrl[:] = self._cmd_queue.popleft()
            else:
                self.data.ctrl[:] = self._cmd_queue[0]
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
                # success는 2초 유지 조건이 이어지는 동안 매번 다시 나온다: 성공 뒤 구간(REALFT_POST_S)에서는 끊지 않아야
                # 한 스텝이 원래 길이(1/hz초)만큼 진행된다
                if ev.success and not (REALFT_POST_S > 0.0 and self._post_until is not None):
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
        if REALFT_ZPEN_W > 0.0:
            z_ee = float(self.kin.fk(self.data.qpos[:5])[0][2])
            if z_ee > REALFT_ZPEN_M:
                terms["ee_high"] = -REALFT_ZPEN_W * (z_ee - REALFT_ZPEN_M) / 0.01
        if REALFT_GRIPPEN_W > 0.0:
            st_g = self.last_state
            if st_g.fixed_contact and st_g.moving_contact:
                sq = float(self.data.qpos[5]) - float(self.q_target[5])
                if sq > REALFT_GRIP_SQ_RAD:
                    terms["grip_squeeze"] = -REALFT_GRIPPEN_W * (sq - REALFT_GRIP_SQ_RAD) / 0.05
        if REALFT_RELPEN_W > 0.0 or REALFT_RELSHIFT_W > 0.0:
            m_r = self.metrics; st_r = self.last_state
            jaw_now = float(self.data.qpos[5])
            if m_r.set_down:
                if self._rel_ref_xy is None:
                    self._rel_ref_xy = st_r.cube_xyz[:2].copy(); self._rel_prev_shift = 0.0
                if REALFT_RELPEN_W > 0.0 and self._rel_prev_jaw is not None and jaw_now < self._rel_prev_jaw - 0.005:
                    terms["reclose"] = -REALFT_RELPEN_W * (self._rel_prev_jaw - jaw_now) / 0.05
                if REALFT_RELSHIFT_W > 0.0:
                    d_r = float(np.linalg.norm(st_r.cube_xyz[:2] - self._rel_ref_xy))
                    inc = d_r - max(self._rel_prev_shift, REALFT_RELSHIFT_FREE_M)
                    if inc > 0.0:
                        terms["release_shift"] = -REALFT_RELSHIFT_W * inc / 0.001
                    self._rel_prev_shift = max(self._rel_prev_shift, d_r)
            else:
                self._rel_ref_xy = None
            self._rel_prev_jaw = jaw_now
        if "ee_high" in terms or "grip_squeeze" in terms or "reclose" in terms or "release_shift" in terms:
            reward = float(sum(terms.values()))
        self.prev_action = act.copy()

        cube = self.last_state.cube_xyz
        cube_lost = bool(
            (not np.isfinite(cube).all())
            or cube[2] < self.floor_z - 0.03
            or abs(cube[1]) > 0.25
            or cube[0] < 0.05
            or cube[0] > 0.55
        )
        succ_flag = bool(events.success)
        post_done = False
        if REALFT_POST_S > 0.0:
            if self._post_until is None:
                if events.success:
                    self._post_until = float(self.data.time) + REALFT_POST_S
            else:
                st_p = self.last_state
                in_goal_p = bool(st_p.overhang <= 1.0e-9)
                pr = {"post_keep": 0.0}
                if st_p.robot_contact:
                    pr["post_touch"] = -REALFT_POST_TOUCH_W
                elif in_goal_p:
                    pr["post_keep"] = REALFT_POST_KEEP_W
                if not in_goal_p:
                    pr["post_lost"] = -REALFT_POST_LOST_PEN
                    self._post_lost = True
                    post_done = True
                terms = pr
                reward = float(sum(pr.values()))
            succ_flag = self._post_until is not None and not self._post_lost
            terminated = bool(post_done or cube_lost)
        else:
            terminated = bool(events.success or cube_lost)
        if REALFT_POST_S > 0.0 and self._post_until is not None:
            # 성공 뒤 구간은 회차 제한 시간과 상관없이 _post_until까지 이어 가고, 끝은 truncation으로 처리한다
            # (정책은 남은 시간을 모르므로 '그 뒤로도 계속 놓아 둔다'고 보고 bootstrap하는 편이 맞다).
            truncated = bool(float(self.data.time) >= self._post_until - 1.0e-9 and not terminated)
        else:
            truncated = bool((self.step_count >= self.max_steps or self.data.time >= self.duration_s - 1e-9) and not terminated)
        reason = "success" if succ_flag and (terminated or truncated) else "cube_out" if cube_lost else "timeout" if truncated else None
        return self._build_obs(), reward, terminated, truncated, self._build_info(succ_flag, reason, terms)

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
