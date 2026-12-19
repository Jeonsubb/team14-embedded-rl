"""정책 관측 벡터 (28차원). 시뮬레이션과 실물이 같은 함수를 쓴다.

실물에서 얻을 수 있는 값만 사용한다.
  - 관절 각도 6개           : /real/joint_states (시뮬: qpos)
  - gripperframe 위치       : 관절 각도로 FK 계산
  - 큐브 x, y, yaw          : 탑 카메라 (시뮬: 실제 위치 + 선택적 잡음)
  - 큐브 z                  : 카메라로는 모르므로 '추정' (잡았으면 손끝 높이, 아니면 작업면)
  - 잡음 여부 추정          : 닫기 명령 중 그리퍼 각도가 덜 닫힘
"""

from __future__ import annotations

import math

import numpy as np

OBS_SIZE = 28
XYZ_LOW = np.array([0.10, -0.20, -0.02])
XYZ_HIGH = np.array([0.48, 0.20, 0.16])
REL_SCALE = 0.15


def _norm(value, low, high):
    return 2.0 * (np.asarray(value, dtype=np.float64) - low) / (high - low) - 1.0


def estimate_cube_z(grasped: bool, eef_z: float, surface_z: float,
                    half_size: float, grasp_z_offset: float) -> float:
    if grasped:
        return eef_z + grasp_z_offset
    return surface_z + half_size


def build_observation(*, q6, joint_ranges, eef_xyz, cube_xy, cube_yaw, cube_z,
                      goal_xy, gripper_closed_cmd: bool, grasp_estimate: bool,
                      previous_action, time_fraction: float, cube_visible: bool = True) -> np.ndarray:
    q6 = np.asarray(q6, dtype=np.float64)
    ranges = np.asarray(joint_ranges, dtype=np.float64)
    eef = np.asarray(eef_xyz, dtype=np.float64)
    cube = np.array([cube_xy[0], cube_xy[1], cube_z], dtype=np.float64)
    goal = np.array([goal_xy[0], goal_xy[1]], dtype=np.float64)
    yaw4 = 4.0 * float(cube_yaw)     # 90도 대칭이므로 4배 각으로 표현하면 연속적
    vector = np.concatenate((
        _norm(q6, ranges[:, 0], ranges[:, 1]),                       # 6
        _norm(eef, XYZ_LOW, XYZ_HIGH),                               # 3
        _norm(cube, XYZ_LOW, XYZ_HIGH),                              # 3
        (cube - eef) / REL_SCALE,                                    # 3
        (goal - cube[:2]) / REL_SCALE,                               # 2
        [math.sin(yaw4), math.cos(yaw4)],                            # 2
        [1.0 if gripper_closed_cmd else -1.0,
         1.0 if grasp_estimate else -1.0,
         1.0 if cube_visible else -1.0],                             # 3
        np.asarray(previous_action, dtype=np.float64).reshape(4),    # 4
        [2.0 * float(time_fraction) - 1.0],                          # 1
        [(cube[2] - eef[2]) / 0.05],                                 # 1 (높이 차 강조)
    ))
    if vector.shape != (OBS_SIZE,):
        raise RuntimeError(f"관측 크기 오류: {vector.shape}")
    return np.clip(vector, -1.0, 1.0).astype(np.float32)
