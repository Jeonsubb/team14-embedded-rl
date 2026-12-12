"""Pure-NumPy analytic FK and 5-DOF damped least-squares IK matching official robot.xml.

Zero MuJoCo dependency so the exact same kinematics run identically in WSL training
and on Jetson hardware deployment.
"""
from __future__ import annotations

import numpy as np

# Exact kinematic chain from official week13 robot.xml (base -> gripper, 5 revolute Z-joints)
CHAIN_OFFSETS = np.array([
    [ 0.0388353, -8.97657e-09,  0.0624],
    [-0.0303992, -0.0182778,   -0.0542],
    [-0.11257,   -0.028,        1.73763e-16],
    [-0.1349,     0.0052,       3.62355e-17],
    [ 5.55112e-17, -0.0611,     0.0181],
], dtype=np.float64)

CHAIN_QUATS = np.array([
    [ 3.56167e-16,  1.22818e-15, -1.0,         -4.14635e-16],
    [ 0.5,         -0.5,         -0.5,         -0.5],
    [ 0.707107,    -5.98613e-17, -2.58051e-17,  0.707107],
    [ 0.707107,     9.58722e-16, -7.51313e-16, -0.707107],
    [ 0.0172091,   -0.0172091,    0.706897,     0.706897],
], dtype=np.float64)

# Official robot.xml rigid-body geometry (verified 0.00 um against MuJoCo)
PINCH_LOCAL = np.array([0.0045, 0.0, -0.094], dtype=np.float64)
MOVING_JAW_POS = np.array([0.0202, 0.0188, -0.0234], dtype=np.float64)
MOVING_JAW_QUAT = np.array([0.7071067811865476, 0.7071067811865476, 0.0, 0.0], dtype=np.float64)
FIXED_PAD_LOCAL = np.array([-0.011406, -0.000218, -0.098147], dtype=np.float64)
MOVING_PAD_LOCAL = np.array([-0.007992, -0.064454, 0.021990], dtype=np.float64)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


CHAIN_FRAMES = np.array([quat_to_mat(q) for q in CHAIN_QUATS], dtype=np.float64)
MOVING_JAW_FRAME = quat_to_mat(MOVING_JAW_QUAT)


CLAMP_IK = __import__("os").environ.get("CLAMP_IK", "1") == "1"
IK_ADAPT_MULT = int(__import__("os").environ.get("IK_ADAPT_MULT", "4"))
IK_ADAPT_ERR_M = float(__import__("os").environ.get("IK_ADAPT_ERR_M", "0.005"))
# IK_RETRY=1: 오차가 IK_RETRY_ERR_M보다 크게 남으면(접힌 자세에서 어깨 하한·팔꿈치 상한에 함께 걸려 제자리에 묶이는 경우)
# 준비 자세 쪽 고정 시작값(어깨·팔꿈치·손목 굽힘만 바꾸고 회전 관절은 그대로)에서 한 번 더 풀고, 오차가 절반 이하일 때만 그 해를 쓴다.
# 큐브와 무관한 고정 규칙이다. 보통 상태(오차 10 mm 이하)에서는 결과가 바뀌지 않는다.
IK_RETRY = __import__("os").environ.get("IK_RETRY", "1") == "1"
IK_RETRY_ERR_M = float(__import__("os").environ.get("IK_RETRY_ERR_M", "0.010"))
IK_RETRY_SEED = [float(v) for v in __import__("os").environ.get("IK_RETRY_SEED", "-0.45,0.98,0.08").split(",")]

class ArmKinematics:
    """Fast analytic FK & 5-DOF IK (XYZ + pitch + horizontal jaw closing axis)."""

    def __init__(self, q_low: np.ndarray, q_high: np.ndarray, ori_weight: float = 0.085):
        self.q_low = np.asarray(q_low[:5], dtype=np.float64)
        self.q_high = np.asarray(q_high[:5], dtype=np.float64)
        self.ori_weight = float(ori_weight)
        self.damping = 1.0e-4 * np.eye(5, dtype=np.float64)

    def fk(self, q5: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (pinch_xyz, approach_axis, closing_axis, R_gripper) in base_link frame."""
        pos = np.zeros(3, dtype=np.float64)
        R = np.eye(3, dtype=np.float64)
        c = np.cos(q5)
        s = np.sin(q5)
        for i in range(5):
            pos = pos + R @ CHAIN_OFFSETS[i]
            R = R @ CHAIN_FRAMES[i]
            ci, si = c[i], s[i]
            Rz = np.array([[ci, -si, 0.0], [si, ci, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R = R @ Rz
        pinch = pos + R @ PINCH_LOCAL
        # approach points along fingertip (-Z_gripper), closing axis is +X_gripper (fixed -> moving jaw)
        return pinch, -R[:, 2].copy(), R[:, 0].copy(), R

    def jaw_pads(self, q6: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Exact 6-joint robot.xml FK for (p_fixed, p_moving, gap_mid, jaw_opening) with ZERO fitted constants."""
        pinch, _, _, R_g = self.fk(q6[:5])
        g_origin = pinch - R_g @ PINCH_LOCAL
        p_fixed = g_origin + R_g @ FIXED_PAD_LOCAL
        jaw = float(q6[5])
        cj, sj = np.cos(jaw), np.sin(jaw)
        Rz_j = np.array([[cj, -sj, 0.0], [sj, cj, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_m = R_g @ MOVING_JAW_FRAME @ Rz_j
        p_moving = g_origin + R_g @ MOVING_JAW_POS + R_m @ MOVING_PAD_LOCAL
        gap_mid = 0.5 * (p_fixed + p_moving)
        jaw_opening = float(np.linalg.norm(p_moving - p_fixed))
        return p_fixed, p_moving, gap_mid, jaw_opening

    def fk_with_jacobian(self, q5: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (state_5d, J_5x5, pinch_xyz).

        state_5d = [x, y, z, w * approach_z, w * closing_z]
        where approach_z = -R[2, 2] = -sin(pitch), closing_z = R[2, 0].
        """
        origins = np.empty((5, 3), dtype=np.float64)
        axes = np.empty((5, 3), dtype=np.float64)
        pos = np.zeros(3, dtype=np.float64)
        R = np.eye(3, dtype=np.float64)
        c = np.cos(q5)
        s = np.sin(q5)
        for i in range(5):
            pos = pos + R @ CHAIN_OFFSETS[i]
            R = R @ CHAIN_FRAMES[i]
            origins[i] = pos
            axes[i] = R[:, 2]
            ci, si = c[i], s[i]
            Rz = np.array([[ci, -si, 0.0], [si, ci, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R = R @ Rz
        pinch = pos + R @ PINCH_LOCAL
        w = self.ori_weight
        # approach = -R[:, 2] => approach_z = -R[2, 2]
        # closing  =  R[:, 0] => closing_z  =  R[2, 0]
        state = np.array([pinch[0], pinch[1], pinch[2], -w * R[2, 2], w * R[2, 0]], dtype=np.float64)
        J = np.empty((5, 5), dtype=np.float64)
        J[:3] = np.cross(axes, pinch - origins).T
        # d(v)/dq_j = axis_j x v => (axis_j x v)_z = axis_jx * v_y - axis_jy * v_x
        app = -R[:, 2]
        cls = R[:, 0]
        J[3] = w * (axes[:, 0] * app[1] - axes[:, 1] * app[0])
        J[4] = w * (axes[:, 0] * cls[1] - axes[:, 1] * cls[0])
        return state, J, pinch

    def solve_ik(
        self,
        target_xyz: np.ndarray,
        target_pitch_rad: float,
        q_seed: np.ndarray,
        max_iters: int = 10,
        max_step_rad: float = 0.22,
    ) -> tuple[np.ndarray, float]:
        """Solve 5-DOF IK from q_seed for target pinch XYZ, downward pitch, and horizontal jaws."""
        q_best, err_best = self._solve_ik_once(target_xyz, target_pitch_rad, q_seed, max_iters, max_step_rad)
        if IK_RETRY and err_best > IK_RETRY_ERR_M:
            seed2 = np.asarray(q_seed[:5], dtype=np.float64).copy()
            seed2[1:4] = IK_RETRY_SEED
            q2, err2 = self._solve_ik_once(target_xyz, target_pitch_rad, seed2, max_iters, max_step_rad)
            if err2 < 0.5 * err_best:
                return q2, err2
        return q_best, err_best

    def _solve_ik_once(self, target_xyz, target_pitch_rad, q_seed, max_iters, max_step_rad):
        w = self.ori_weight
        desired = np.array([
            float(target_xyz[0]),
            float(target_xyz[1]),
            float(target_xyz[2]),
            -w * np.sin(target_pitch_rad),
            0.0,
        ], dtype=np.float64)
        q = np.clip(np.asarray(q_seed[:5], dtype=np.float64).copy(), self.q_low, self.q_high)
        best_q = q
        best_err = np.inf
        n_total = max_iters * (IK_ADAPT_MULT if IK_ADAPT_MULT > 1 else 1)
        for it in range(n_total):
            state, J, _ = self.fk_with_jacobian(q)
            err = desired - state
            norm = float(np.linalg.norm(err))
            if norm < best_err:
                best_err = norm
                best_q = q
            if norm < 3.0e-4:
                break
            # IK_ADAPT_MULT: 정해진 반복 뒤에도 오차가 IK_ADAPT_ERR_M보다 크면(접힌 자세 근처에서 IK가 제자리에 묶이는 경우) 더 반복한다.
            # 보통 상태는 max_iters 안에 수렴하므로 결과가 바뀌지 않는다.
            if it >= max_iters and best_err < IK_ADAPT_ERR_M:
                break
            dq = np.linalg.solve(J.T @ J + self.damping, J.T @ err)
            if CLAMP_IK:
                # 관절 한계에 닿은 관절이 한계 밖으로 더 가려 하면 그 관절을 빼고 나머지 관절로 다시 푼다
                # (접힌 자세 근처에서 팔꿈치가 상한에 붙어 IK가 멈추는 함정 방지)
                Jc = J.copy()
                for _k in range(2):
                    sat = ((q <= self.q_low + 1e-6) & (dq < 0.0)) | ((q >= self.q_high - 1e-6) & (dq > 0.0))
                    if not sat.any():
                        break
                    Jc[:, sat] = 0.0
                    dq = np.linalg.solve(Jc.T @ Jc + self.damping, Jc.T @ err)
                    dq[sat] = 0.0
            max_dq = float(np.max(np.abs(dq)))
            if max_dq > max_step_rad:
                dq *= max_step_rad / max_dq
            q_next = np.clip(q + dq, self.q_low, self.q_high)
            if float(np.max(np.abs(q_next - q))) < 1.0e-6:
                break
            q = q_next
        return best_q, best_err
