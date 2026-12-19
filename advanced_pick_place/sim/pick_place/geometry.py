"""큐브 기하 계산 (numpy만 사용).

MuJoCo가 없어도 동작하므로 성공 판정 테스트와 실물(ROS) 노드에서도 그대로 쓴다.
"""

from __future__ import annotations

import math

import numpy as np


def wrap_angle(angle: float) -> float:
    """각도를 [-pi, pi) 범위로 감싼다."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def fold_yaw_90(yaw: float) -> float:
    """정육면체는 90도마다 같은 모양이므로 yaw를 [-pi/4, pi/4) 로 접는다."""
    return (yaw + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0


def cube_corners(center, rotation, half: float) -> np.ndarray:
    """큐브 꼭짓점 8개 (8, 3)."""
    center = np.asarray(center, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                     dtype=np.float64)
    return center + (rotation @ (half * signs).T).T


def bottom_corners(center, rotation, half: float) -> np.ndarray:
    """가장 낮은 꼭짓점 4개 = 현재 밑면."""
    corners = cube_corners(center, rotation, half)
    return corners[np.argsort(corners[:, 2])[:4]]


def corners_inside_square(corners, square_center_xy, square_half: float) -> bool:
    """꼭짓점 전부가 축 정렬 정사각형 안에 있는가 (과제: 밑면 전체가 목표 영역 안)."""
    offset = np.abs(np.asarray(corners)[:, :2] - np.asarray(square_center_xy, dtype=np.float64))
    return bool(np.all(offset <= square_half))


def is_flat(bottom, tolerance: float) -> bool:
    """밑면 꼭짓점 높이 차가 tolerance 이하이면 평평하게 놓인 것으로 본다."""
    z = np.asarray(bottom)[:, 2]
    return bool(float(np.max(z) - np.min(z)) <= tolerance)


def yaw_from_rotation(rotation) -> float:
    """큐브 회전행렬에서 수직축 기준 yaw를 구한다 (큐브가 옆으로 누워도 동작)."""
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    vertical = int(np.argmax(np.abs(rotation[2, :])))
    axis = rotation[:, (vertical + 1) % 3]
    return math.atan2(axis[1], axis[0])


def quat_wxyz_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))
