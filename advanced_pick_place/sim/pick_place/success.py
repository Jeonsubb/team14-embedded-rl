"""과제 공통 성공 조건 판정기 (보상과 분리). numpy만 사용.

Advanced 성공 조건 (TERM_PROJECT.pdf 1.3):
  ① 큐브를 잡고 밑면을 작업면에서 들어 올린다      → lifted (한 번이라도)
  ② 목표 영역으로 운반하여 놓는다
  ③ 그리퍼를 완전히 해제한다                      → released
  ④ 밑면 전체(네 꼭짓점)가 50x50 mm 안             → inside
  ⑤ ②~④ 상태를 2초(40 step) 이상 유지              → hold_count >= hold_steps
  ⑥ 30초(600 step) 안에 완료
밀기만 한 경우(① 없음) 또는 잡은 채 위치만 맞춘 경우(③ 없음)는 성공이 아니다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import bottom_corners, corners_inside_square, is_flat


@dataclass
class SuccessState:
    lifted: bool = False
    carried: bool = False
    lowered: bool = False
    grasped: bool = False
    inside: bool = False
    on_surface: bool = False
    released: bool = False
    placed: bool = False          # 운반 후 목표 안에서 바닥에 놓고 로봇 접촉 해제
    hold_count: int = 0
    success: bool = False
    stage: int = 0                # 0 접근, 1 잡음, 2 들어올림, 3 목표 위 내려놓음, 4 성공


class SuccessChecker:
    def __init__(self, task: dict) -> None:
        self.surface_z = float(task["surface_z_m"])
        self.half = float(task["cube_half_size_m"])
        self.goal_xy = np.asarray(task["goal"]["center_xy"], dtype=np.float64)
        self.goal_half = float(task["goal"]["half_size_m"])
        s = task["success"]
        self.hold_steps = int(s["hold_steps"])
        self.lift_margin = float(s["lift_margin_m"])
        self.surface_tol = float(s["on_surface_tol_m"])
        self.flat_tol = float(s["flat_tol_m"])
        self.release_rad = float(s["release_gripper_rad"])
        self.state = SuccessState()

    def reset(self) -> None:
        self.state = SuccessState()

    def update(self, *, cube_center, cube_rotation, gripper_rad: float,
               both_jaws_touch: bool, robot_touches_cube: bool) -> SuccessState:
        st = self.state
        bottom = bottom_corners(cube_center, cube_rotation, self.half)
        lowest = float(np.min(bottom[:, 2]))
        st.grasped = bool(both_jaws_touch)
        if st.grasped and lowest > self.surface_z + self.lift_margin:
            st.lifted = True
        st.inside = corners_inside_square(bottom, self.goal_xy, self.goal_half)
        if st.grasped and st.lifted and st.inside and lowest > self.surface_z + self.surface_tol:
            st.carried = True
        elif not st.inside:
            st.carried = False
        near_surface = abs(lowest - self.surface_z) <= self.surface_tol
        st.on_surface = bool(near_surface and is_flat(bottom, self.flat_tol))
        # 그리퍼를 열면서 큐브가 평평하게 자리 잡을 수 있다.
        if not st.carried or not near_surface:
            st.lowered = False
        elif st.grasped:
            st.lowered = True
        st.released = bool(gripper_rad >= self.release_rad and not robot_touches_cube)
        st.placed = bool(st.lowered and st.on_surface and st.released)
        st.hold_count = st.hold_count + 1 if st.placed else 0
        if st.hold_count >= self.hold_steps:
            st.success = True
        if st.success:
            st.stage = 4
        elif st.lowered:
            st.stage = 3
        elif st.lifted and st.grasped:
            st.stage = 2
        elif st.grasped:
            st.stage = 1
        else:
            st.stage = 0
        return st
