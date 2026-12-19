"""SAC 학습 (week12 train.py 구조를 Pick-and-place에 맞게 수정).

예)
  # 동작 확인용 짧은 학습
  python -m pick_place.train --run-name smoke --steps 3000
  # 비교실험: 기본(simple 보상) vs 개선(staged 보상 + 스크립트 시범)
  python -m pick_place.train --run-name simple_v1 --reward simple
  python -m pick_place.train --run-name staged_demo_v1 --reward staged --demo-episodes 30
결과: outputs/<run-name>/policy_best.zip, policy_final.zip, history.csv, tensorboard/
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from .env import PickPlaceEnv, load_config, project_dir
from .evaluate import evaluate
from .reward import REWARDS


def fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def main() -> None:
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.monitor import Monitor

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--reward", choices=REWARDS, default=None)
    parser.add_argument("--demo-episodes", type=int, default=None,
                        help="스크립트 시범 에피소드 수 (Replay Buffer 사전 채우기)")
    parser.add_argument("--bc-epochs", type=int, default=0,
                        help="SAC 전에 성공한 시범의 행동을 모방하는 학습 횟수")
    parser.add_argument("--randomize", action="store_true", help="마찰·질량·관측 잡음 무작위화 켜기")
    parser.add_argument("--resume", default=None, help="이어서 학습할 정책 zip 경로")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto / cuda / cpu (기본: config.yaml)")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    cfg = load_config()
    tr = cfg["training"]
    if args.device:
        tr["device"] = args.device
    if args.reward:
        cfg["reward"]["mode"] = args.reward
    if args.randomize:
        cfg["task"]["randomization"]["enabled"] = True
        cfg["task"]["observation"]["noise_xy_m"] = max(cfg["task"]["observation"]["noise_xy_m"], 0.003)
        cfg["task"]["observation"]["noise_yaw_rad"] = max(cfg["task"]["observation"]["noise_yaw_rad"], 0.05)
        cfg["task"]["cube_spawn"]["extra_noise_m"] = max(cfg["task"]["cube_spawn"]["extra_noise_m"], 0.005)
    total = int(args.steps or tr["total_timesteps"])
    demo_episodes = int(tr["demo_episodes"] if args.demo_episodes is None else args.demo_episodes)
    if args.bc_epochs < 0 or (args.bc_epochs and (demo_episodes <= 0 or args.resume)):
        parser.error("--bc-epochs는 양수인 --demo-episodes와 새 학습에서 사용하세요")
    seed = int(args.seed if args.seed is not None else tr["seed"])

    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = project_dir() / "outputs" / run_name
    if run_dir.exists():
        parser.error(f"이미 있는 run 입니다: {run_dir}  (--run-name 을 바꾸세요)")
    (run_dir / "checkpoints").mkdir(parents=True)
    # 어떤 설정으로 학습했는지 기록 (보고서·재현용)
    shutil.copyfile(Path(__file__).with_name("reward.py"), run_dir / "reward_used.py")
    (run_dir / "run_config.yaml").write_text(yaml.safe_dump(
        {**cfg, "effective": {"total_timesteps": total, "seed": seed, "reward": cfg["reward"]["mode"],
                              "demo_episodes": demo_episodes, "bc_epochs": args.bc_epochs,
                              "randomize": args.randomize}},
        sort_keys=False, allow_unicode=True), encoding="utf-8")

    env = Monitor(PickPlaceEnv(config=cfg), filename=str(run_dir / "training.monitor.csv"),
                  info_keywords=("is_success", "stage", "failure_reason"))
    eval_env = PickPlaceEnv(config=cfg)

    if args.resume:
        model = SAC.load(args.resume, env=env, device=tr["device"])
        model.tensorboard_log = str(run_dir / "tensorboard")
        # 이전 run의 경험(Replay Buffer)이 저장돼 있으면 같이 불러온다 (없으면 빈 버퍼로 이어서 학습)
        buf = Path(args.resume).with_name("replay_buffer.pkl")
        if buf.exists():
            model.load_replay_buffer(str(buf))
            print(f"Replay Buffer 불러옴: {model.replay_buffer.size()} transition")
        else:
            print("Replay Buffer 없음 → 빈 버퍼로 이어서 학습 (초반 잠깐 성능이 흔들릴 수 있음)")
    else:
        model = SAC(
            "MlpPolicy", env,
            learning_rate=float(tr["learning_rate"]),
            buffer_size=int(tr["buffer_size"]),
            learning_starts=int(tr["learning_starts"]),
            batch_size=int(tr["batch_size"]),
            gamma=float(tr["gamma"]),
            tau=float(tr["tau"]),
            ent_coef=tr["ent_coef"],
            train_freq=int(tr["train_freq"]),
            gradient_steps=int(tr["gradient_steps"]),
            policy_kwargs={"net_arch": list(tr["network_architecture"])},
            tensorboard_log=str(run_dir / "tensorboard"),
            seed=seed, device=tr["device"], verbose=1,
        )

    # ---------------------------------------------------- 개선 방법: 스크립트 시범을 Buffer에 넣기
    if demo_episodes > 0:
        from .scripted import run_episode
        demo_env = PickPlaceEnv(config=cfg)
        successes = 0
        imitation_obs, imitation_actions = [], []
        episode = []

        def collect(obs, next_obs, action, reward, terminated, truncated, info):
            info = dict(info)
            info["TimeLimit.truncated"] = bool(truncated and not terminated)
            transition = (obs[None], next_obs[None], np.asarray(action)[None],
                          np.array([reward]), np.array([terminated or truncated]), [info])
            if args.bc_epochs:
                episode.append(transition)
            else:
                model.replay_buffer.add(*transition)

        for k in range(demo_episodes):
            episode.clear()
            r = run_episode(demo_env, seed=900_000 + k, collect=collect)
            if r["success"]:
                successes += 1
                for transition in episode:
                    model.replay_buffer.add(*transition)
                    imitation_obs.append(transition[0][0])
                    imitation_actions.append(transition[2][0])
        demo_env.close()
        print(f"시범 {demo_episodes}회 (성공 {successes}) → Replay Buffer {model.replay_buffer.size()} transition")
        if args.bc_epochs:
            if not successes:
                env.close()
                eval_env.close()
                raise SystemExit("성공한 시범이 0개입니다. 스크립트의 실패 단계를 먼저 확인하세요.")
            observations = torch.as_tensor(np.asarray(imitation_obs), device=model.device)
            targets = torch.as_tensor(np.asarray(imitation_actions), device=model.device)
            model.policy.set_training_mode(True)
            for epoch in range(args.bc_epochs):
                indices = torch.randperm(len(observations), device=model.device)
                for batch in indices.split(int(tr["batch_size"])):
                    actions = model.actor(observations[batch], deterministic=True)
                    loss = torch.nn.functional.mse_loss(actions, targets[batch])
                    model.actor.optimizer.zero_grad()
                    loss.backward()
                    model.actor.optimizer.step()
                if (epoch + 1) % 10 == 0 or epoch + 1 == args.bc_epochs:
                    print(f"[시범 모방] {epoch + 1}/{args.bc_epochs} | 마지막 배치 MSE {loss.item():.4f}", flush=True)
            # 성공 경험으로 버퍼를 채웠으므로 모방 정책으로 첫 rollout을 시작한다.
            model.learning_starts = 0

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t0 = time.monotonic()
            self.next = int(tr["progress_interval"])
            self.recent = []

        def _on_step(self) -> bool:
            for info in self.locals.get("infos", []):
                if "episode" in info:
                    self.recent.append((info.get("is_success", False), info.get("stage", 0)))
                    self.recent = self.recent[-100:]
            if self.recent:
                self.logger.record("rollout/success_rate_100", float(np.mean([s for s, _ in self.recent])))
                self.logger.record("rollout/max_stage_100", float(np.mean([g for _, g in self.recent])))
            if self.num_timesteps >= self.next:
                el = time.monotonic() - self.t0
                eta = (total - self.num_timesteps) * el / max(self.num_timesteps, 1)
                sr = np.mean([s for s, _ in self.recent]) if self.recent else 0.0
                print(f"진행 {self.num_timesteps}/{total} | 경과 {fmt(el)} | 남은 시간 {fmt(eta)} "
                      f"| 최근 100회 성공률 {sr:.0%}", flush=True)
                self.next += int(tr["progress_interval"])
            return True

    class Validation(BaseCallback):
        def __init__(self):
            super().__init__()
            self.best = (-1.0, -1.0)
            self.path = run_dir / "history.csv"
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(["timesteps", "success_rate", "mean_max_stage"])

        def check(self, model, step: int) -> None:
            summary, _ = evaluate(eval_env, lambda o: model.predict(o, deterministic=True)[0],
                                  range(*tr["validation_seeds"]))
            key = (summary["success_rate"], summary["mean_max_stage"])
            with self.path.open("a", newline="") as f:
                csv.writer(f).writerow([step, *key])
            if key > self.best:
                self.best = key
                model.save(str(run_dir / "policy_best"))
            print(f"[검증] step {step}: 성공률 {key[0]:.0%}, 평균 단계 {key[1]:.2f}", flush=True)

        def _on_step(self) -> bool:
            if self.num_timesteps % int(tr["validation_interval"]) == 0:
                self.check(self.model, self.num_timesteps)
            return True

    validation = Validation()
    callbacks = CallbackList([
        Progress(), validation,
        CheckpointCallback(int(tr["checkpoint_frequency"]), str(run_dir / "checkpoints"), "sac_pick"),
    ])
    t0 = time.monotonic()
    try:
        if args.bc_epochs:
            validation.check(model, 0)
        print(f"Device: {model.device}")
        print(f"Run: {run_name} | 보상 {cfg['reward']['mode']} | 시범 {demo_episodes} | {total} step")
        model.learn(total_timesteps=total, callback=callbacks, log_interval=int(tr["log_interval"]),
                    tb_log_name="sac_pick", reset_num_timesteps=not args.resume)
    finally:
        model.save(str(run_dir / "policy_final"))
        try:   # 나중에 --resume 으로 이어서 학습할 때 쓰는 경험 데이터 (수백 MB)
            model.save_replay_buffer(str(run_dir / "replay_buffer.pkl"))
        except Exception as e:
            print(f"Replay Buffer 저장 실패 (이어서 학습은 가능): {e}")
        if not (run_dir / "policy_best.zip").exists():
            shutil.copyfile(run_dir / "policy_final.zip", run_dir / "policy_best.zip")
        (project_dir() / "outputs" / "latest_run.txt").write_text(run_name, encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps({
            "run_name": run_name, "timesteps": int(model.num_timesteps),
            "training_seconds": time.monotonic() - t0}, indent=2), encoding="utf-8")
        print(f"저장: {run_dir / 'policy_final.zip'} | 학습 시간 {fmt(time.monotonic() - t0)}")
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
