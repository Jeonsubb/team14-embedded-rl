"""MuJoCo Viewer로 동작을 눈으로 확인한다 (WSLg 화면 필요).

예)
  python -m pick_place.view --scripted --seed 3          # 스크립트 정답 동작
  python -m pick_place.view --run staged_demo_v1 --seed 3  # 학습한 정책
  python -m pick_place.view --idle                         # 준비 자세만 띄워 놓고 보기
Viewer에서 Tab/Shift+Tab: 패널, 마우스 우클릭 드래그: 이동, 스크롤: 확대
"""

from __future__ import annotations

import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

from .env import PickPlaceEnv, project_dir
from .evaluate import STAGE_NAMES, resolve_model_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run")
    parser.add_argument("--model", default="best", choices=["best", "final"])
    parser.add_argument("--checkpoint", type=int, default=None, metavar="STEP",
                        help="학습 중간 저장본 보기 (예: --checkpoint 100000 → checkpoints/sac_pick_100000_steps.zip)")
    parser.add_argument("--scripted", action="store_true")
    parser.add_argument("--idle", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--speed", type=float, default=1.0, help="재생 속도 배율 (보기용)")
    args = parser.parse_args()

    from . import __version__
    print(f"[pick_place 코드 버전 {__version__}]")
    env = PickPlaceEnv()
    policy = None
    if args.scripted:
        from .scripted import ScriptedPolicy
        policy = ScriptedPolicy(env)
    elif args.run:
        from stable_baselines3 import SAC
        if args.checkpoint is not None:
            ckpt_dir = project_dir() / "outputs" / args.run / "checkpoints"
            path = ckpt_dir / f"sac_pick_{args.checkpoint}_steps.zip"
            if not path.exists():
                have = sorted(p.name for p in ckpt_dir.glob("sac_pick_*_steps.zip"))
                parser.error(f"{path.name} 없음. 있는 것: {', '.join(have) or '(아직 없음)'}")
        else:
            path = resolve_model_path(args.run, args.model)
        print(f"정책: {path}")
        model = SAC.load(str(path), device="auto")
    elif not args.idle:
        parser.error("--scripted, --run, --idle 중 하나를 지정하세요")

    dt = env.model.opt.timestep * env.frame_skip / args.speed
    viewer = mujoco.viewer.launch_passive(env.model, env.data)
    try:
        viewer.opt.sitegroup[3] = 1      # gripperframe, moving_fingertip 표시

        def draw_marker():
            """IK 제어점(잡는 점)을 노란 구로 표시 — 두 턱 사이 가운데에 있어야 한다."""
            env.kin.set_joints(env.q6())
            p = env.to_world(env.kin.eef_position())
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                mujoco.mjv_initGeom(viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([0.004, 0, 0]), p, np.eye(3).flatten(),
                                    np.array([1.0, 0.9, 0.0, 0.9], dtype=np.float32))
                viewer.user_scn.ngeom = 1
        for ep in range(args.episodes):
            seed = args.seed + ep
            obs, info = env.reset(seed=seed)
            if policy is not None:
                policy.reset()
            print(f"seed {seed}: 큐브 시작 ({info['start_x']:.3f}, {info['start_y']:+.3f}), "
                  f"yaw {np.degrees(info['start_yaw']):+.0f}°")
            if args.idle:
                while viewer.is_running():
                    draw_marker()
                    viewer.sync()
                    time.sleep(0.05)
                break
            last_stage, last_phase = -1, ""
            while viewer.is_running():
                t0 = time.time()
                action = policy.act() if policy is not None else model.predict(obs, deterministic=True)[0]
                obs, _, terminated, truncated, info = env.step(action)
                draw_marker()
                viewer.sync()
                phase = policy.phase_name if policy is not None else ""
                if info["stage"] != last_stage or phase != last_phase:
                    print(f"  t={info['sim_time_s']:5.2f}s 단계: {STAGE_NAMES[info['stage']]}"
                          + (f" | phase {phase} | 그리퍼 {env.q6()[5]:.2f}rad" if policy is not None else ""))
                    last_stage, last_phase = info["stage"], phase
                if terminated or truncated:
                    print(f"  → {'성공' if info['is_success'] else '실패: ' + info['failure_reason']} "
                          f"({info['sim_time_s']:.1f}s)")
                    time.sleep(1.0)
                    break
                time.sleep(max(0.0, dt - (time.time() - t0)))
    except KeyboardInterrupt:
        print("Ctrl+C → 종료합니다")
    finally:
        # 프로세스를 바로 끝내서 창도 함께 닫는다.
        # (viewer.close()를 부르면 WSL에서 화면 스레드와 충돌해 Segmentation fault가 났다)
        os._exit(0)


if __name__ == "__main__":
    main()
