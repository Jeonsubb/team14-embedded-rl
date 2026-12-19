"""환경 점검 — 학습 전에 반드시 실행한다.

  python -m pick_place.check_env

확인 내용
  1) 준비 자세 IK 오차, 그리퍼가 아래를 보는지 (하향 오차)
  2) 목표 영역 위(0.39, 0, 낮은 높이)까지 하향 자세로 손이 닿는지
  3) wrist_roll 을 돌리면 턱 방향(jaw yaw)이 바뀌는지 (자동 정렬이 가능한지)
  4) Seed 0~4 시작 배치가 과제 범위 안인지
  5) 무작위 action 300 step 동안 오류·NaN 없이 동작하는지 + Gymnasium API 검사
"""

from __future__ import annotations

import math

import numpy as np

from .env import PickPlaceEnv
from .robot import WRIST_ROLL


def main() -> None:
    env = PickPlaceEnv()
    kin = env.kin
    print("== 1) 준비 자세 ==")
    q, err = env._ready_joints()
    kin.set_joints(q)
    print(f"ready_xyz IK 오차 {err*1000:.2f} mm | 하향 오차 {math.degrees(kin.pointing_down_error()):.1f}° "
          f"| 관절 {np.round(q, 3).tolist()}")

    print("\n== 2) 작업 위치 도달 (하향 자세) ==")
    rest_z = env.surface_z + env.half
    for name, xyz in [("시작영역 가까운쪽", (0.27, 0.06, rest_z)), ("시작영역 먼쪽", (0.33, -0.06, rest_z)),
                      ("목표 중심 놓기", (0.39, 0.0, rest_z + 0.002)), ("목표 위 운반", (0.39, 0.0, rest_z + 0.05))]:
        sol = q.copy()
        for _ in range(4):
            sol, e = kin.solve_ik(xyz, sol)
        flag = "OK" if e < 0.003 else "도달 못함"
        print(f"{name:12s} {xyz} → 위치 오차 {e*1000:5.2f} mm, 그리퍼 기울기(수직 기준) "
              f"{math.degrees(kin.pointing_down_error()):5.1f}°  [{flag}]")
    print("(멀수록 그리퍼가 앞으로 기우는 것은 정상. 위치 오차가 3 mm 이하인지가 중요)")

    print("\n== 3) wrist_roll → 턱 방향 ==")
    for roll in (-0.5, 0.0, 0.5):
        qq = q.copy()
        qq[WRIST_ROLL] = roll
        kin.set_joints(qq)
        print(f"wrist_roll {roll:+.1f} rad → jaw yaw {math.degrees(kin.jaw_yaw()):+7.1f}°")
    print("(roll 변화만큼 jaw yaw가 바뀌어야 자동 정렬이 동작한다)")
    from .robot import GRIPPER
    for g in (0.0, 0.4, 0.8):
        qq = q.copy()
        qq[GRIPPER] = g
        kin.set_joints(qq)
        gap = np.linalg.norm(kin.data.site_xpos[kin.tip_site] - kin.data.site_xpos[kin.eef_site])
        print(f"gripper {g:.1f} rad → moving_fingertip~gripperframe 거리 {gap*1000:5.1f} mm")
    print("(각도가 클수록 거리가 커지면 '큰 값 = 열림'이 맞다. 열림일 때 25 mm 큐브가 들어갈 만큼 벌어져야 한다)")
    d = (kin.jaw_center_local - kin.eef_local) * 1000
    print(f"IK 제어점: {kin.control_point} | 잡는 점 - gripperframe (gripper 몸체 좌표) = "
          f"[{d[0]:+.1f}, {d[1]:+.1f}, {d[2]:+.1f}] mm, 거리 {np.linalg.norm(d):.1f} mm")
    print("(view 에서 노란 점이 두 턱 사이 가운데에 있는지 확인)")

    print("\n== 4) 시작 배치 ==")
    for seed in range(5):
        _, info = env.reset(seed=seed)
        p = info["cube_position"]
        print(f"seed {seed}: 큐브 ({p[0]:.3f}, {p[1]:+.3f}, z {p[2]:.4f}) yaw {math.degrees(info['start_yaw']):+.0f}°")

    print("\n== 5) 무작위 action ==")
    from gymnasium.utils.env_checker import check_env
    check_env(PickPlaceEnv(), skip_render_check=True)
    obs, _ = env.reset(seed=0)
    total, rejected = 0.0, 0
    for _ in range(300):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert np.all(np.isfinite(obs)) and np.isfinite(r)
        total += r
        rejected += int(info["ik_rejected"])
        if term or trunc:
            obs, _ = env.reset()
    print(f"보상 합 {total:.2f}, IK 거부 {rejected}/300 → Gymnasium API OK")
    env.close()


if __name__ == "__main__":
    main()
