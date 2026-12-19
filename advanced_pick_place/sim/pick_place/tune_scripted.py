"""정답 동작(scripted)의 설정값 조합을 자동으로 시험해서 성공률이 가장 높은 값을 찾는다.

  python3 -m pick_place.tune_scripted                 # 기본: seed 0~9, 16개 조합 (약 5~15분)
  python3 -m pick_place.tune_scripted --seeds 20      # 더 정확하게 (시간 2배)

config.yaml 은 바꾸지 않는다. 결과를 보고 가장 좋은 값을 config.yaml 에 직접 적는다.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import time
from collections import Counter

from . import __version__
from .env import PickPlaceEnv, load_config
from .scripted import ScriptedPolicy

GRID = {
    "close_rad": [0.0, -0.05, -0.10, -0.17],      # 닫기 명령 (작을수록 세게 쥠)
    "jaw_center_depth_m": [0.006, 0.010],          # 큐브를 손가락 안쪽으로 얼마나 깊이 잡나
    "down_weight": [0.5, 0.2],                     # 그리퍼를 수직으로 세우려는 강도
}


def apply(cfg: dict, close_rad: float, depth: float, down_weight: float) -> dict:
    cfg = copy.deepcopy(cfg)
    ctrl = cfg["task"]["control"]
    ctrl["gripper"]["close_rad"] = close_rad
    ctrl["gripper"].setdefault("jaw_geometry_closed_rad", 0.0)
    ctrl["ik"]["jaw_center_depth_m"] = depth
    ctrl["ik"]["down_weight"] = down_weight
    return cfg


def run(cfg: dict, seeds: range) -> dict:
    env = PickPlaceEnv(config=cfg)
    ok, reasons, drops = 0, Counter(), Counter()
    for seed in seeds:
        policy = ScriptedPolicy(env, quiet=True)
        env.reset(seed=seed)
        while True:
            _, _, terminated, truncated, info = env.step(policy.act())
            if terminated or truncated:
                break
        if info["is_success"]:
            ok += 1
        else:
            reasons[f"{info['failure_reason']}@{policy.phase_name}"] += 1
        drops.update(policy.drops)
    env.close()
    return {"ok": ok, "reasons": reasons, "drops": drops}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    print(f"[pick_place 코드 버전 {__version__}]  seed 0~{args.seeds - 1}, 조합 "
          f"{len(list(itertools.product(*GRID.values())))}개\n")
    base = load_config()
    seeds = range(args.seeds)
    rows = []
    print(" close_rad | depth  | down_w | 성공      | 놓친 단계(횟수)              | 실패 이유@마지막 phase")
    for close_rad, depth, dw in itertools.product(*GRID.values()):
        t0 = time.time()
        r = run(apply(base, close_rad, depth, dw), seeds)
        rows.append((r["ok"], close_rad, depth, dw))
        drops = ", ".join(f"{k}:{v}" for k, v in r["drops"].most_common()) or "-"
        reasons = ", ".join(f"{k}:{v}" for k, v in r["reasons"].most_common(3)) or "-"
        print(f"  {close_rad:+.2f}    | {depth:.3f}  |  {dw:.1f}   | {r['ok']:2d}/{len(seeds)}     "
              f"| {drops:28s} | {reasons}   ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(reverse=True)
    ok, close_rad, depth, dw = rows[0]
    print(f"\n가장 좋은 조합: {ok}/{len(seeds)} 성공")
    print("config.yaml 에 이렇게 적으세요:")
    print(f"    gripper:  close_rad: {close_rad}")
    print(f"    ik:       jaw_center_depth_m: {depth}")
    print(f"    ik:       down_weight: {dw}")


if __name__ == "__main__":
    main()
