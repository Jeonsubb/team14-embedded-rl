"""로봇 기구학(FK/IK)과 action → 6관절 목표 변환.

시뮬레이션 환경(env.py)과 실물 정책 실행 노드(policy_runner)가 **같은 코드**를 쓴다.
→ 시뮬에서 학습한 정책이 실물에서도 같은 의미의 명령을 내도록 하기 위함.

- IK 제어점: `gripperframe` site (week12와 동일)
- IK 관절: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex (4개)
  위치 오차 + '그리퍼가 아래를 향함' 오차를 같이 줄인다 (down_weight).
- wrist_roll: 규칙 기반 보조 제어 (열려 있을 때는 큐브 면에, 잡은 뒤에는 목표 사각형 방향에 턱 정렬)
- gripper: action[3] > 0 이면 닫기, <= 0 이면 열기 (속도 제한 적용)

방향은 모델의 축 부호를 몰라도 되도록 위치로부터 구한다.
  approach = gripperframe - gripper 몸체 원점      (손목 → 손끝 방향)
  closing  = moving_fingertip - gripperframe 에서 approach 성분을 뺀 것 (턱이 벌어진 방향)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import mujoco
import numpy as np

from .geometry import fold_yaw_90, wrap_angle

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper")
PAN, LIFT, ELBOW, WRIST_FLEX, WRIST_ROLL, GRIPPER = range(6)
IK_JOINTS = [PAN, LIFT, ELBOW, WRIST_FLEX]


def name_id(model: mujoco.MjModel, kind, name: str) -> int:
    index = int(mujoco.mj_name2id(model, kind, name))
    if index < 0:
        raise ValueError(f"MuJoCo 모델에 {name!r} 이(가) 없습니다")
    return index


class ArmKinematics:
    """MuJoCo 모델을 '계산기'로 사용하는 FK/IK (물리 시뮬레이션과 별도의 MjData 사용)."""

    def __init__(self, model: mujoco.MjModel, ik_config: dict, gripper_config: Optional[dict] = None) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.joint_ids = np.array([name_id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES])
        self.qpos_adr = model.jnt_qposadr[self.joint_ids].astype(int)
        self.dof_adr = model.jnt_dofadr[self.joint_ids].astype(int)
        self.ranges = model.jnt_range[self.joint_ids].copy()
        self.eef_site = name_id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.tip_site = name_id(model, mujoco.mjtObj.mjOBJ_SITE, "moving_fingertip")
        self.base_site = name_id(model, mujoco.mjtObj.mjOBJ_SITE, "baseframe")
        self.gripper_body = name_id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")

        self.iterations = int(ik_config["iterations"])
        self.damping = float(ik_config["damping"])
        self.max_step = float(ik_config["max_step_rad"])
        self.down_weight = float(ik_config["down_weight"])
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

        # ---- IK 제어점: gripperframe 또는 '두 턱 사이 가운데(jaw_center)'
        self.control_point = str(ik_config.get("control_point", "jaw_center"))
        if self.control_point not in ("gripperframe", "jaw_center"):
            raise ValueError("ik.control_point 는 gripperframe 또는 jaw_center")
        gripper_config = gripper_config or {}
        self._compute_jaw_geometry(
            closed_rad=float(gripper_config.get("jaw_geometry_closed_rad", gripper_config.get("close_rad", 0.0))),
            open_rad=float(gripper_config.get("open_rad", 0.8)),
            gap=float(ik_config.get("jaw_center_gap_m", 0.0125)),
            depth=float(ik_config.get("jaw_center_depth_m", 0.006)),
        )

    def _local(self, p_world) -> np.ndarray:
        """world 점 → gripper 몸체 좌표 (wrist_roll 뒤의 몸체라 턱과 함께 돈다)."""
        R = self.data.xmat[self.gripper_body].reshape(3, 3)
        return R.T @ (np.asarray(p_world) - self.data.xpos[self.gripper_body])

    def _compute_jaw_geometry(self, closed_rad: float, open_rad: float, gap: float, depth: float) -> None:
        """두 턱 사이 '잡는 점'을 gripper 몸체 좌표로 한 번 계산해 둔다.

        - 그리퍼를 완전히 닫으면 움직이는 턱 끝(moving_fingertip)이 고정 턱 끝에 닿는다
          → 그 위치 = 고정 턱 끝 (tip_closed)
        - 열린 위치와의 차이 = 턱이 벌어지는 방향 (closing_dir)
        - 잡는 점 = 고정 턱 끝 + 큐브 반 폭(gap)만큼 벌어지는 방향 + 손끝에서 depth 만큼 위
          (손가락 끝이 아니라 손가락 안쪽 면으로 잡도록, 끝이 바닥에 닿지 않도록)
        """
        q = np.zeros(6)
        q[GRIPPER] = closed_rad
        self.set_joints(q)
        tip_closed = self._local(self.data.site_xpos[self.tip_site])
        eef_local = self._local(self.data.site_xpos[self.eef_site])
        q[GRIPPER] = open_rad
        self.set_joints(q)
        tip_open = self._local(self.data.site_xpos[self.tip_site])
        approach = eef_local / max(float(np.linalg.norm(eef_local)), 1e-9)
        closing = tip_open - tip_closed
        closing = closing - np.dot(closing, approach) * approach
        closing = closing / max(float(np.linalg.norm(closing)), 1e-9)
        self.approach_local = approach
        self.closing_local = closing
        self.jaw_center_local = tip_closed + gap * closing - depth * approach
        self.eef_local = eef_local
        self.cp_local = self.jaw_center_local if self.control_point == "jaw_center" else eef_local

    def control_point_world(self) -> np.ndarray:
        R = self.data.xmat[self.gripper_body].reshape(3, 3)
        return self.data.xpos[self.gripper_body] + R @ self.cp_local

    # ---------------------------------------------------------------- 상태
    def set_joints(self, q6: Sequence[float]) -> None:
        self.data.qpos[self.qpos_adr] = np.asarray(q6, dtype=np.float64)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    # ---------------------------------------------------------------- 좌표 변환
    def _base_rot(self) -> np.ndarray:
        return self.data.site_xmat[self.base_site].reshape(3, 3).copy()

    def to_world(self, p_base) -> np.ndarray:
        return self.data.site_xpos[self.base_site] + self._base_rot() @ np.asarray(p_base, dtype=np.float64)

    def to_base(self, p_world) -> np.ndarray:
        return self._base_rot().T @ (np.asarray(p_world, dtype=np.float64) - self.data.site_xpos[self.base_site])

    def vec_to_base(self, v_world) -> np.ndarray:
        return self._base_rot().T @ np.asarray(v_world, dtype=np.float64)

    # ---------------------------------------------------------------- FK 결과 (set_joints 후 사용)
    def eef_position(self) -> np.ndarray:
        """IK 제어점(기본: 두 턱 사이 잡는 점)의 base_link 위치."""
        return self.to_base(self.control_point_world())

    def _approach_world(self) -> np.ndarray:
        v = self.data.site_xpos[self.eef_site] - self.data.xpos[self.gripper_body]
        return v / max(float(np.linalg.norm(v)), 1e-9)

    def pointing_down_error(self) -> float:
        """손끝 방향이 수직 아래와 이루는 각 (rad). 0이면 정확히 아래를 봄."""
        a = self.vec_to_base(self._approach_world())
        return math.acos(float(np.clip(-a[2], -1.0, 1.0)))

    def jaw_yaw(self) -> float:
        """두 턱이 벌어진 방향의 base XY 평면 각도 (rad)."""
        R = self.data.xmat[self.gripper_body].reshape(3, 3)
        v = self.vec_to_base(R @ self.closing_local)
        return math.atan2(v[1], v[0])

    # ---------------------------------------------------------------- IK
    def solve_ik(self, target_base, q6_seed) -> tuple[np.ndarray, float]:
        """우선순위 IK. 반환: (6관절 해, 위치 오차 m). wrist_roll·gripper는 seed 값 유지.

        1순위: 잡는 점 위치 (3개 값)를 4관절로 정확히 맞춘다 (damped least squares)
        2순위: 남는 자유도(null space) 1개로 그리퍼를 최대한 수직 아래로 향하게 한다.
        → 가까운 곳은 수직으로, 멀리(X 0.39 m 목표 등) 손이 안 닿는 곳은 위치를 지키면서 앞으로 기울어진다.
           (예전 방식은 수직을 지키려다 위치가 어긋나 목표까지 못 갔다)
        """
        q = np.asarray(q6_seed, dtype=np.float64).copy()
        self.set_joints(q)
        target_world = self.to_world(target_base)
        down_world = -self._base_rot()[:, 2]
        cols = self.dof_adr[IK_JOINTS]
        for _ in range(self.iterations):
            self.set_joints(q)
            point = self.control_point_world()
            pos_err = target_world - point
            self._jacp[:] = 0.0
            self._jacr[:] = 0.0
            mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr, point, self.gripper_body)
            jp = self._jacp[:, cols]                                   # 3 x 4
            jp_pinv = jp.T @ np.linalg.inv(jp @ jp.T + (self.damping ** 2) * np.eye(3))
            delta = jp_pinv @ pos_err
            if self.down_weight > 0.0:
                rot_err = np.cross(self._approach_world(), down_world)  # 수직에서 기운 정도
                jr = self._jacr[:, cols]
                tilt_fix = jr.T @ np.linalg.solve(jr @ jr.T + 0.05 * np.eye(3), rot_err)
                null = np.eye(len(cols)) - jp_pinv @ jp                # 위치를 바꾸지 않는 방향
                delta = delta + self.down_weight * (null @ tilt_fix)
            elif np.linalg.norm(pos_err) < 1e-5:
                break
            delta = np.clip(delta, -self.max_step, self.max_step)
            for k, j in enumerate(IK_JOINTS):
                q[j] = np.clip(q[j] + delta[k], self.ranges[j, 0], self.ranges[j, 1])
        self.set_joints(q)
        error = float(np.linalg.norm(target_world - self.control_point_world()))
        return q, error


@dataclass
class ActionResult:
    joint_targets: np.ndarray
    eef_target: np.ndarray
    ik_error: float
    ik_rejected: bool
    gripper_closed: bool


class ActionMapper:
    """정책 action [dx, dy, dz, grip] (각 -1~1) → 6관절 목표."""

    def __init__(self, kin: ArmKinematics, control: dict) -> None:
        self.kin = kin
        self.scale = np.asarray(control["action_scale_m"], dtype=np.float64)
        self.low = np.asarray(control["eef_low"], dtype=np.float64)
        self.high = np.asarray(control["eef_high"], dtype=np.float64)
        self.max_joint_delta = float(control["max_joint_delta_rad"])
        g = control["gripper"]
        self.open_rad = float(g["open_rad"])
        self.close_rad = float(g["close_rad"])
        self.gripper_rate = float(g["max_rate_rad_per_step"])
        self.grasp_margin = float(g["grasp_detect_margin_rad"])
        r = control["wrist_roll"]
        self.roll_auto = bool(r["auto_align"])
        self.roll_rate = float(r["max_rate_rad_per_step"])
        self.roll_base = float(r.get("base_rad", 0.0))
        self.roll_max_offset = float(r.get("max_offset_rad", np.pi / 4))
        self.roll_goal_min_z = float(r.get("goal_align_min_z_m", 0.03))
        self.roll_cube_min_z = float(r.get("cube_align_min_z_m", 0.025))
        ik = control["ik"]
        self.max_ik_error = float(ik["max_accepted_error_m"])
        self.backoff = [float(s) for s in ik["backoff_scales"]]
        self.closed = False
        self.gripper_cmd = self.open_rad
        self.roll_cmd = 0.0

    def reset(self, measured_q6) -> None:
        self.closed = False
        self.gripper_cmd = float(measured_q6[GRIPPER])
        self.roll_cmd = float(measured_q6[WRIST_ROLL])

    def grasp_estimate(self, measured_gripper: float) -> bool:
        """닫기 명령이 끝까지(close_rad) 나갔는데도 그리퍼가 다 닫히지 못함 = 무언가를 물고 있음.
        (닫히는 도중에는 아직 '잡음'이 아니다.)
        시뮬·실물 모두 관절 측정값만으로 판단하므로 똑같이 쓸 수 있다."""
        command_done = abs(self.gripper_cmd - self.close_rad) < 1e-6
        return self.closed and command_done and measured_gripper > self.close_rad + self.grasp_margin

    def _roll_step(self, measured: np.ndarray, cube_yaw: Optional[float]) -> float:
        if not self.roll_auto:
            return self.roll_base           # 자동 정렬을 끄면 base_rad 고정
        # 열려 있음                      → 큐브 면에 정렬 (잡을 준비)
        # 닫는 중 / 아직 못 잡음 / 덜 들림 → 그대로 유지 (닫는 도중에 돌리면 큐브를 쳐 버림)
        # 잡고 충분히 들어 올림           → 목표 사각형(yaw 0)에 정렬 (놓을 준비)
        q = measured.copy()
        q[WRIST_ROLL] = self.roll_cmd
        self.kin.set_joints(q)
        if self.closed:
            if not self.grasp_estimate(float(measured[GRIPPER])):
                return self.roll_cmd
            if self.kin.eef_position()[2] < self.roll_goal_min_z:
                return self.roll_cmd
            desired = 0.0
        else:
            # 열려 있어도 손이 낮으면(턱이 큐브 옆에 있으면) 돌리지 않는다.
            # 놓는 순간·내려가는 중에 손목이 돌면 턱이 큐브를 쳐서 튕겨 낸다.
            if self.kin.eef_position()[2] < self.roll_cube_min_z:
                return self.roll_cmd
            desired = cube_yaw
        if desired is None:
            return self.roll_cmd
        yaw0 = self.kin.jaw_yaw()
        # 턱이 닫히는 방향이 큐브 면의 법선(= 큐브 yaw 방향 또는 그 +90도)과 같아야 한다.
        # 정육면체는 90도 대칭이므로 오차를 [-45도, 45도)로 접으면 가장 가까운 면을 고른다.
        error = fold_yaw_90(desired - yaw0)
        # roll을 조금 돌렸을 때 jaw_yaw가 얼마나 변하는지 수치 미분 (축 부호를 몰라도 됨)
        eps = 0.05
        q[WRIST_ROLL] = self.roll_cmd + eps
        self.kin.set_joints(q)
        gain = wrap_angle(self.kin.jaw_yaw() - yaw0) / eps
        if abs(gain) < 0.3:   # 그리퍼가 아래를 보지 않으면 roll로 yaw를 바꿀 수 없음
            return self.roll_cmd
        step = float(np.clip(error / gain, -self.roll_rate, self.roll_rate))
        low, high = self.kin.ranges[WRIST_ROLL]
        # base_rad ±max_offset 안에서만 돌린다 → 항상 '가로' 잡기 자세를 유지
        low = max(low, self.roll_base - self.roll_max_offset)
        high = min(high, self.roll_base + self.roll_max_offset)
        return float(np.clip(self.roll_cmd + step, low, high))

    def apply(self, action, measured_q6, cube_yaw: Optional[float]) -> ActionResult:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(4), -1.0, 1.0)
        measured = np.asarray(measured_q6, dtype=np.float64).copy()

        # 1) 그리퍼: 부호로 열기/닫기 결정, 속도 제한
        self.closed = bool(a[3] > 0.0)
        target = self.close_rad if self.closed else self.open_rad
        self.gripper_cmd += float(np.clip(target - self.gripper_cmd, -self.gripper_rate, self.gripper_rate))

        # 2) wrist_roll 보조 정렬
        self.roll_cmd = self._roll_step(measured, cube_yaw)

        # 3) 손끝 위치 이동 → IK (안 되면 이동량을 줄여 다시 시도)
        seed = measured.copy()
        seed[WRIST_ROLL] = self.roll_cmd
        self.kin.set_joints(seed)
        eef = self.kin.eef_position()
        eef_target = np.clip(eef + a[:3] * self.scale, self.low, self.high)
        requested = eef_target - eef
        solution, best_error, rejected = seed.copy(), float("inf"), True
        for s in self.backoff:
            q, err = self.kin.solve_ik(eef + s * requested, seed)
            best_error = min(best_error, err)
            if err <= self.max_ik_error:
                solution, best_error, rejected = q, err, False
                break

        # 4) 관절 속도 제한 (실물 max_vel과 동일) 후 6관절 목표 완성
        targets = solution.copy()
        arm = slice(0, 4)
        targets[arm] = np.clip(targets[arm], measured[arm] - self.max_joint_delta,
                               measured[arm] + self.max_joint_delta)
        targets[WRIST_ROLL] = self.roll_cmd
        targets[GRIPPER] = self.gripper_cmd
        targets = np.clip(targets, self.kin.ranges[:, 0], self.kin.ranges[:, 1])
        return ActionResult(targets, eef_target, best_error, rejected, self.closed)
