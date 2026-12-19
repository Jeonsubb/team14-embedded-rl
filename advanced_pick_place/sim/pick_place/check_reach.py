"""팔이 각 X 위치에서 '얼마나 낮게까지' 내려갈 수 있는지 측정한다.

  python3 -m pick_place.check_reach
  python3 -m pick_place.check_reach --down-weight 0.0     # 수직 유지 조건을 끄면 어떻게 되는지 비교

실제 동작과 같은 방식(매 step 조금씩 IK)으로 위에서부터 1 mm씩 내려 보며,
IK가 거부되기 직전의 가장 낮은 높이를 기록한다.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from .env import PickPlaceEnv, load_config


def lowest_z(env: PickPlaceEnv, x: float, y: float, start_z: float = 0.08) -> tuple[float, float, np.ndarray]:
    kin = env.kin
    q, _ = env._ready_joints()
    max_err = float(env.task["control"]["ik"]["max_accepted_error_m"])
    # 먼저 (x, y, start_z) 로 이동
    for _ in range(6):
        q, err = kin.solve_ik([x, y, start_z], q)
    if err > 0.003:
        return float("nan"), err, q
    best_z, best_q = start_z, q.copy()
    z = start_z
    while z > -0.02:
        z -= 0.001
        q_new, err = kin.solve_ik([x, y, z], best_q)
        if err > 0.002 or err > max_err:
            break
        best_z, best_q = z, q_new
    return best_z, err, best_q


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--down-weight", type=float, default=None)
    args = parser.parse_args()
    cfg = load_config()
    if args.down_weight is not None:
        cfg["task"]["control"]["ik"]["down_weight"] = args.down_weight
    env = PickPlaceEnv(config=cfg)
    rest_z = env.surface_z + env.half
    need = rest_z + float(cfg["scripted"]["place_z_offset_m"])
    print(f"down_weight = {cfg['task']['control']['ik']['down_weight']}")
    print(f"큐브를 바닥에 놓으려면 잡는 점이 z ≈ {need*1000:.1f} mm 까지 내려가야 함\n")
    print("   X(m)  |  가장 낮은 잡는 점 z | 그리퍼 기울기 | 관절 [pan lift elbow wflex]       | 판정")
    for x in (0.27, 0.30, 0.33, 0.36, 0.39, 0.415):
        z, err, q = lowest_z(env, x, 0.0)
        if math.isnan(z):
            print(f"  {x:.3f}  |  z 0.08 에도 도달 못함 (오차 {err*1000:.1f} mm)")
            continue
        env.kin.set_joints(q)
        tilt = math.degrees(env.kin.pointing_down_error())
        ok = "OK" if z <= need + 0.001 else f"{(z - need)*1000:.0f} mm 모자람"
        limits = env.kin.ranges[:4]
        at_limit = [n for n, v, (lo, hi) in zip(("pan", "lift", "elbow", "wflex"), q[:4], limits)
                    if v < lo + 0.02 or v > hi - 0.02]
        lim = f" (관절 한계: {', '.join(at_limit)})" if at_limit else ""
        print(f"  {x:.3f}  |  {z*1000:7.1f} mm         | {tilt:6.1f}°      | {np.round(q[:4], 2)} | {ok}{lim}")
    env.close()


if __name__ == "__main__":
    main()
