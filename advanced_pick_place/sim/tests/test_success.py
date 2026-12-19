"""성공 판정기 단위 테스트 (numpy, PyYAML만 필요 — MuJoCo 없이 실행 가능).

  python -m tests.test_success
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# env.py(mujoco 필요)를 거치지 않도록 모듈을 직접 불러온다
from pick_place.geometry import corners_inside_square, bottom_corners, fold_yaw_90  # noqa: E402
from pick_place.success import SuccessChecker  # noqa: E402

TASK = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))["task"]
SURF = TASK["surface_z_m"]
HALF = TASK["cube_half_size_m"]
REST_Z = SURF + HALF


def rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def test_inside_square():
    # yaw 0 이면 중심 허용 오차 ±12.5 mm
    assert corners_inside_square(bottom_corners([0.390 + 0.012, 0, REST_Z], rot(0), HALF), [0.39, 0], 0.025)
    assert not corners_inside_square(bottom_corners([0.390 + 0.013, 0, REST_Z], rot(0), HALF), [0.39, 0], 0.025)
    # 45도 돌아가면 꼭짓점이 17.7 mm 나가므로 허용 오차가 약 ±7.3 mm 로 줄어든다
    assert corners_inside_square(bottom_corners([0.390 + 0.007, 0, REST_Z], rot(math.pi / 4), HALF), [0.39, 0], 0.025)
    assert not corners_inside_square(bottom_corners([0.390 + 0.008, 0, REST_Z], rot(math.pi / 4), HALF), [0.39, 0], 0.025)


def test_fold_yaw():
    assert abs(fold_yaw_90(math.pi / 2)) < 1e-9
    assert abs(fold_yaw_90(math.radians(100)) - math.radians(10)) < 1e-9


def run(checker, cube, gripper, both, touch, n=1):
    st = None
    for _ in range(n):
        st = checker.update(cube_center=cube, cube_rotation=rot(0), gripper_rad=gripper,
                            both_jaws_touch=both, robot_touches_cube=touch)
    return st


def test_push_only_is_not_success():
    c = SuccessChecker(TASK)
    st = run(c, [0.39, 0, REST_Z], 0.8, False, False, n=100)   # 들지 않고 목표에 있음
    assert not st.lifted and not st.success


def test_holding_in_gripper_is_not_success():
    c = SuccessChecker(TASK)
    run(c, [0.30, 0, REST_Z + 0.03], 0.3, True, True)              # 잡고 들어 올림
    run(c, [0.39, 0, REST_Z + 0.03], 0.3, True, True)
    st = run(c, [0.39, 0, REST_Z], 0.3, True, True, n=100)          # 잡은 채 목표에 놓음
    assert st.lifted and not st.released and not st.success


def test_full_pick_and_place():
    c = SuccessChecker(TASK)
    run(c, [0.30, 0, REST_Z + 0.03], 0.3, True, True)
    run(c, [0.39, 0, REST_Z + 0.03], 0.3, True, True)
    run(c, [0.39, 0, REST_Z], 0.3, True, True)
    st = run(c, [0.39, 0, REST_Z], 0.8, False, False, n=TASK["success"]["hold_steps"] - 1)
    assert not st.success                                           # 아직 2초 미만
    st = run(c, [0.39, 0, REST_Z], 0.8, False, False)
    assert st.success


def test_hold_resets_when_leaving():
    c = SuccessChecker(TASK)
    run(c, [0.30, 0, REST_Z + 0.03], 0.3, True, True)
    run(c, [0.39, 0, REST_Z + 0.03], 0.3, True, True)
    run(c, [0.39, 0, REST_Z], 0.3, True, True)
    run(c, [0.39, 0, REST_Z], 0.8, False, False, n=20)
    st = run(c, [0.39, 0, REST_Z], 0.8, False, True)                # 로봇이 다시 건드림
    assert st.hold_count == 0


def test_lifting_then_pushing_is_not_success():
    c = SuccessChecker(TASK)
    run(c, [0.30, 0, REST_Z + 0.03], 0.3, True, True)
    run(c, [0.30, 0, REST_Z], 0.8, False, False)
    st = run(c, [0.39, 0, REST_Z], 0.8, False, False, n=100)
    assert st.lifted and not st.carried and not st.success


def test_releasing_above_surface_is_not_success():
    c = SuccessChecker(TASK)
    run(c, [0.30, 0, REST_Z + 0.03], 0.3, True, True)
    run(c, [0.39, 0, REST_Z + 0.03], 0.3, True, True)
    run(c, [0.39, 0, REST_Z + 0.02], 0.8, False, False)
    st = run(c, [0.39, 0, REST_Z], 0.8, False, False, n=100)
    assert st.carried and not st.lowered and not st.success


def test_cube_can_settle_flat_after_release():
    c = SuccessChecker(TASK)
    run(c, [0.39, 0, REST_Z + 0.03], 0.3, True, True)
    angle = math.radians(15)
    cos, sin = math.cos(angle), math.sin(angle)
    rotation = np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]])
    center = [0.39, 0, SURF + HALF * (cos + sin)]
    st = c.update(cube_center=center, cube_rotation=rotation, gripper_rad=0.3,
                  both_jaws_touch=True, robot_touches_cube=True)
    assert st.lowered and not st.on_surface
    st = c.update(cube_center=center, cube_rotation=rotation, gripper_rad=0.8,
                  both_jaws_touch=False, robot_touches_cube=False)
    assert st.hold_count == 0
    st = run(c, [0.39, 0, REST_Z], 0.8, False, False, n=TASK["success"]["hold_steps"])
    assert st.success


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"All {len(tests)} tests passed")
