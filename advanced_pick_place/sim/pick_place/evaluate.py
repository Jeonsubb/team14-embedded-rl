"""학습한 정책을 정해진 Seed로 평가하고 결과를 CSV/JSON으로 저장한다.

예)
  python -m pick_place.evaluate --run staged_demo --seeds final        # 과제 Seed 0~9
  python -m pick_place.evaluate --run staged_demo --seeds comparison   # 비교실험 Seed 1000~1049
  python -m pick_place.evaluate --scripted --seeds final               # 스크립트 동작 평가
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .env import PickPlaceEnv, load_config, project_dir

STAGE_NAMES = ["접근", "잡기", "들어올림", "목표에 놓음", "성공"]


def run_policy_episode(env: PickPlaceEnv, predict, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    total, max_stage = 0.0, 0
    while True:
        action = predict(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        max_stage = max(max_stage, info["stage"])
        if terminated or truncated:
            break
    return {
        "seed": seed,
        "start_x": round(info["start_x"], 4), "start_y": round(info["start_y"], 4),
        "start_yaw_deg": round(float(np.degrees(info["start_yaw"])), 1),
        "success": bool(info["is_success"]),
        "max_stage": max_stage, "max_stage_name": STAGE_NAMES[max_stage],
        "end_reason": "success" if info["is_success"] else (info["failure_reason"] or "unknown"),
        "sim_time_s": round(info["sim_time_s"], 2),
        "return": round(total, 2),
    }


def evaluate(env: PickPlaceEnv, predict, seeds) -> tuple[dict, list[dict]]:
    rows = [run_policy_episode(env, predict, s) for s in seeds]
    summary = {
        "episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "mean_max_stage": float(np.mean([r["max_stage"] for r in rows])),
        "lift_rate": float(np.mean([r["max_stage"] >= 2 for r in rows])),
        "mean_success_time_s": float(np.mean([r["sim_time_s"] for r in rows if r["success"]]))
        if any(r["success"] for r in rows) else None,
    }
    return summary, rows


def seed_list(cfg: dict, which: str) -> list[int]:
    if which == "final":
        return list(range(*cfg["evaluation"]["final_seeds"]))
    if which == "comparison":
        return list(range(*cfg["evaluation"]["comparison_seeds"]))
    return [int(s) for s in which.split(",")]


def resolve_model_path(run: str, model: str) -> Path:
    run_dir = project_dir() / "outputs" / run
    path = run_dir / f"policy_{model}.zip"
    if not path.is_file():
        raise SystemExit(f"정책 파일이 없습니다: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="outputs/<run> 이름")
    parser.add_argument("--model", default="best", choices=["best", "final"])
    parser.add_argument("--seeds", default="final", help="final / comparison / 0,1,2")
    parser.add_argument("--scripted", action="store_true", help="스크립트 동작 평가")
    args = parser.parse_args()

    cfg = load_config()
    seeds = seed_list(cfg, args.seeds)
    env = PickPlaceEnv(config=cfg)
    if args.scripted:
        from .scripted import ScriptedPolicy
        policy = ScriptedPolicy(env)
        original_reset = env.reset

        def reset_with_policy(**kw):
            policy.reset()
            return original_reset(**kw)
        env.reset = reset_with_policy
        predict = lambda obs: policy.act()
        out_dir = project_dir() / "outputs" / "scripted_eval"
    else:
        if not args.run:
            parser.error("--run 또는 --scripted 가 필요합니다")
        from stable_baselines3 import SAC
        model = SAC.load(str(resolve_model_path(args.run, args.model)), device="auto")
        predict = lambda obs: model.predict(obs, deterministic=True)[0]
        out_dir = project_dir() / "outputs" / args.run / "evaluations"

    summary, rows = evaluate(env, predict, seeds)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.seeds.replace(',', '_')}_{'scripted' if args.scripted else args.model}"
    with (out_dir / f"eval_{tag}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / f"eval_{tag}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    for r in rows:
        print(f"seed {r['seed']:5d} | 시작 ({r['start_x']:.3f}, {r['start_y']:+.3f}, {r['start_yaw_deg']:+6.1f}°) "
              f"| {'성공' if r['success'] else '실패'} | 최대 단계 {r['max_stage_name']:6s} "
              f"| {r['sim_time_s']:5.1f}s | {r['end_reason']}")
    print(f"\n성공률 {summary['success_rate']:.0%} | 들어올림 비율 {summary['lift_rate']:.0%} "
          f"| 평균 최대 단계 {summary['mean_max_stage']:.2f}")
    print(f"저장: {out_dir / f'eval_{tag}.csv'}")
    env.close()


if __name__ == "__main__":
    main()
