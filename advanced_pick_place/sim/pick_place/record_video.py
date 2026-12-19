"""제출용 시뮬레이션 영상 (10회 전체를 영상 1개로) + 결과표.

과제 요구사항 (TERM_PROJECT.pdf 1.4)
  - 최종 정책·설정으로 Seed 0~9, 10회 전체를 하나의 영상으로
  - 각 회차 시작~종료 전체, 회차 내부 편집·배속 금지 (20 fps = 실제 속도로 저장)
  - 회차 번호·Seed·시뮬레이션 경과 시간 표시
  - 마지막에 10회 각각의 성공 여부와 전체 성공률 표시

예) python -m pick_place.record_video --run staged_demo_v1 --model best
결과: outputs/<run>/final_video/sim_10trials.mp4, sim_10trials.csv
"""

from __future__ import annotations

import argparse
import csv

import cv2
import numpy as np

from .env import PickPlaceEnv, load_config, project_dir
from .evaluate import STAGE_NAMES, resolve_model_path, seed_list

W, H = 640, 480


def put(img, text, y, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def compose(env: PickPlaceEnv, lines: list[str]) -> np.ndarray:
    top = cv2.cvtColor(env.render_camera("top_view", W, H), cv2.COLOR_RGB2BGR)
    side = cv2.cvtColor(env.render_camera("side", W, H), cv2.COLOR_RGB2BGR)
    frame = np.hstack([top, side])
    for i, t in enumerate(lines):
        put(frame, t, 28 + 26 * i)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", default="best", choices=["best", "final"])
    parser.add_argument("--seeds", default="final")
    args = parser.parse_args()

    from stable_baselines3 import SAC
    cfg = load_config()
    model_path = resolve_model_path(args.run, args.model)
    model = SAC.load(str(model_path), device="auto")
    env = PickPlaceEnv(config=cfg)
    fps = env.metadata["render_fps"]
    out_dir = project_dir() / "outputs" / args.run / "final_video"
    out_dir.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(out_dir / "sim_10trials.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * W, H))

    rows = []
    for trial, seed in enumerate(seed_list(cfg, args.seeds), start=1):
        obs, info = env.reset(seed=seed)
        start = f"start ({info['start_x']:.3f}, {info['start_y']:+.3f}) yaw {np.degrees(info['start_yaw']):+.0f}deg"
        header = f"Trial {trial}/10 | Seed {seed} | policy {model_path.parent.name}/{model_path.name}"
        intro = compose(env, [header, start, "t = 0.00 s  (ready)"])
        for _ in range(fps // 2):           # 회차 사이 0.5초 안내 화면 (초기화 구간)
            video.write(intro)
        max_stage = 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            max_stage = max(max_stage, info["stage"])
            video.write(compose(env, [
                header, start,
                f"t = {info['sim_time_s']:5.2f} s | stage: {STAGE_NAMES[info['stage']]} "
                f"| hold {info['hold_count']}/{cfg['task']['success']['hold_steps']}",
            ]))
            if terminated or truncated:
                break
        result = "SUCCESS" if info["is_success"] else f"FAIL ({info['failure_reason']})"
        end = compose(env, [header, start, f"t = {info['sim_time_s']:5.2f} s  -> {result}"])
        for _ in range(fps):
            video.write(end)
        rows.append({"trial": trial, "seed": seed, "start_x": round(info["start_x"], 4),
                     "start_y": round(info["start_y"], 4),
                     "start_yaw_deg": round(float(np.degrees(info["start_yaw"])), 1),
                     "success": bool(info["is_success"]), "max_stage": STAGE_NAMES[max_stage],
                     "end_reason": "success" if info["is_success"] else info["failure_reason"],
                     "sim_time_s": round(info["sim_time_s"], 2)})
        print(f"Trial {trial} seed {seed}: {result} ({info['sim_time_s']:.1f}s)", flush=True)

    # 마지막 요약 화면 (5초)
    summary = np.zeros((H, 2 * W, 3), dtype=np.uint8)
    put(summary, "Simulation results (Seed 0-9)", 40, scale=0.9)
    for i, r in enumerate(rows):
        put(summary, f"Trial {r['trial']:2d} | Seed {r['seed']} | {'SUCCESS' if r['success'] else 'FAIL'} "
                     f"| {r['sim_time_s']:.1f}s | {r['end_reason']}", 85 + 30 * i,
            color=(80, 255, 80) if r["success"] else (80, 80, 255))
    rate = np.mean([r["success"] for r in rows])
    put(summary, f"Success rate: {sum(r['success'] for r in rows)}/{len(rows)} = {rate:.0%}", 85 + 30 * len(rows) + 20,
        scale=0.9)
    for _ in range(fps * 5):
        video.write(summary)
    video.release()

    with (out_dir / "sim_10trials.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n성공률 {rate:.0%}\n영상: {out_dir / 'sim_10trials.mp4'}\n표: {out_dir / 'sim_10trials.csv'}")
    env.close()


if __name__ == "__main__":
    main()
