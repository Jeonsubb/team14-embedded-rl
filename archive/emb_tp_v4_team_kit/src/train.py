"""V2 Parallel Asymmetric SAC / PPO trainer with smooth annealing, slow-Jetson DR, and drag/lift telemetry."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from .asymmetric_policy import AsymmetricSACPolicy
from .env import PickPlaceEnv, ROOT


def make_env_fn(
    *,
    action_mode: str,
    obs_mode: str,
    vision_mode: str,
    curriculum_scale: float,
    reverse_prob: float,
    reverse_mode: str,
    episode_duration_s: float,
    xy_noise_std_m: float,
    obs_delay_steps: int,
    obs_delay_max: int,
    camera_stride_max: int,
    occlusion_prob: float,
    parallax_scale: float,
    q_noise_std_rad: float,
    domain_rand: bool,
    floor_collision_pen: float,
    ungrasped_slide_weight: float,
    seed: int,
    rank: int,
):
    def _init():
        env = PickPlaceEnv(
            action_mode=action_mode,
            obs_mode=obs_mode,
            vision_mode=vision_mode,
            curriculum_scale=curriculum_scale,
            reverse_prob=reverse_prob,
            reverse_mode=reverse_mode,
            episode_duration_s=episode_duration_s,
            xy_noise_std_m=xy_noise_std_m,
            obs_delay_steps=obs_delay_steps,
            obs_delay_max=obs_delay_max,
            camera_stride_max=camera_stride_max,
            occlusion_prob=occlusion_prob,
            parallax_scale=parallax_scale,
            q_noise_std_rad=q_noise_std_rad,
            domain_rand=domain_rand,
            floor_collision_pen=floor_collision_pen,
            ungrasped_slide_weight=ungrasped_slide_weight,
        )
        env.reset(seed=seed + rank * 97)
        return Monitor(env)
    return _init


class EvalAndAnnealCallback(BaseCallback):
    def __init__(
        self,
        *,
        out_dir: Path,
        action_mode: str,
        obs_mode: str,
        eval_freq: int,
        eval_episodes: int,
        eval_curriculum: float,
        eval_duration_s: float,
        reverse_prob_start: float = 0.0,
        reverse_prob_end: float = 0.0,
        reverse_anneal_steps: int = 0,
        eval_reverse_prob: float = 0.0,
        eval_reverse_mode: str = "mix",
        xy_noise_std_m: float = 0.0,
        obs_delay_steps: int = 0,
        obs_delay_max: int = 0,
        camera_stride_max: int = 1,
        occlusion_prob: float = 0.0,
        parallax_scale: float = 0.0,
        q_noise_std_rad: float = 0.0,
        floor_collision_pen: float = -0.40,
        ungrasped_slide_weight: float = -30.0,
    ):
        super().__init__()
        self.out_dir = out_dir
        self.action_mode = action_mode
        self.obs_mode = obs_mode
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.eval_curriculum = eval_curriculum
        self.eval_duration_s = eval_duration_s
        self.reverse_prob_start = reverse_prob_start
        self.reverse_prob_end = reverse_prob_end
        self.reverse_anneal_steps = reverse_anneal_steps
        self.cur_reverse_prob = reverse_prob_start
        self.last_anneal_step = 0
        self.eval_reverse_prob = eval_reverse_prob
        self.eval_reverse_mode = eval_reverse_mode
        self.xy_noise_std_m = xy_noise_std_m
        self.obs_delay_steps = obs_delay_steps
        self.obs_delay_max = obs_delay_max
        self.camera_stride_max = camera_stride_max
        self.occlusion_prob = occlusion_prob
        self.parallax_scale = parallax_scale
        self.q_noise_std_rad = q_noise_std_rad
        self.floor_collision_pen = floor_collision_pen
        self.ungrasped_slide_weight = ungrasped_slide_weight
        self.last_eval_step = 0
        self.best_score = (-1.0, -1e9)
        self.t0 = time.perf_counter()
        self.history: list[dict] = []
        self.tr_ep = 0
        self.tr_succ = 0

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.tr_ep += 1
                self.tr_succ += int(info.get("is_success", False))

        if (
            self.reverse_anneal_steps > 0
            and abs(self.reverse_prob_start - self.reverse_prob_end) > 1e-6
            and self.num_timesteps - self.last_anneal_step >= 5_000
        ):
            self.last_anneal_step = self.num_timesteps
            frac = min(1.0, self.num_timesteps / float(self.reverse_anneal_steps))
            new_p = self.reverse_prob_start + frac * (self.reverse_prob_end - self.reverse_prob_start)
            if abs(new_p - self.cur_reverse_prob) > 1e-4:
                self.cur_reverse_prob = float(new_p)
                self.training_env.env_method("set_reverse_prob", self.cur_reverse_prob)

        if self.num_timesteps - self.last_eval_step >= self.eval_freq:
            self.last_eval_step = self.num_timesteps
            self._run_eval()
        return True

    def _run_eval(self) -> None:
        env = PickPlaceEnv(
            action_mode=self.action_mode,
            obs_mode=self.obs_mode,
            vision_mode="exact_xy",
            curriculum_scale=self.eval_curriculum,
            reverse_prob=self.eval_reverse_prob,
            reverse_mode=self.eval_reverse_mode,
            episode_duration_s=self.eval_duration_s,
            xy_noise_std_m=self.xy_noise_std_m,
            obs_delay_steps=self.obs_delay_steps,
            obs_delay_max=self.obs_delay_max,
            camera_stride_max=self.camera_stride_max,
            occlusion_prob=self.occlusion_prob,
            parallax_scale=self.parallax_scale,
            q_noise_std_rad=self.q_noise_std_rad,
            floor_collision_pen=self.floor_collision_pen,
            ungrasped_slide_weight=self.ungrasped_slide_weight,
        )
        stages: dict[str, int] = {}
        successes = 0
        returns = []
        times = []
        margins = []
        drags = []
        max_zs = []
        collisions = 0
        try:
            for i in range(self.eval_episodes):
                obs, _ = env.reset(seed=10000 + i)
                ep_ret = 0.0
                ep_max_z = 0.0
                while True:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, r, term, trunc, info = env.step(action)
                    ep_ret += float(r)
                    ep_max_z = max(ep_max_z, info["clearance_m"] * 1000.0)
                    if term or trunc:
                        st = info["stage"]
                        stages[st] = stages.get(st, 0) + 1
                        drags.append(info["floor_drag_mm"])
                        max_zs.append(ep_max_z)
                        if info["is_success"]:
                            successes += 1
                            times.append(info["elapsed_s"])
                            if info["hold_min_margin_m"] is not None:
                                margins.append(info["hold_min_margin_m"] * 1000.0)
                        collisions += info["floor_collisions"]
                        returns.append(ep_ret)
                        break
        finally:
            env.close()

        sr = successes / self.eval_episodes
        mean_ret = float(np.mean(returns))
        mean_drag = float(np.mean(drags))
        mean_z = float(np.mean(max_zs))
        mean_t = float(np.mean(times)) if times else 0.0
        elapsed = time.perf_counter() - self.t0
        sps = self.num_timesteps / max(elapsed, 1e-6)
        row = {
            "steps": int(self.num_timesteps),
            "wall_s": round(elapsed, 1),
            "sps": round(sps, 1),
            "rev_p": round(self.cur_reverse_prob, 3),
            "success_rate": sr,
            "successes": successes,
            "episodes": self.eval_episodes,
            "mean_return": round(mean_ret, 2),
            "mean_drag_mm": round(mean_drag, 2),
            "mean_max_z_mm": round(mean_z, 1),
            "mean_success_time_s": round(mean_t, 2) if times else None,
            "min_margin_mm": round(float(np.min(margins)), 2) if margins else None,
            "floor_collisions": int(collisions),
            "stages": stages,
        }
        self.history.append(row)
        (self.out_dir / "eval_history.json").write_text(json.dumps(self.history, indent=2))
        print(
            f"[step={self.num_timesteps:7d} | {elapsed:5.1f}s | {sps:4.0f} sps | rev={self.cur_reverse_prob:.2f}] "
            f"SR={successes}/{self.eval_episodes} ({sr*100:5.1f}%) ret={mean_ret:6.1f} "
            f"drag={mean_drag:4.1f}mm z={mean_z:4.1f}mm t={mean_t:4.1f}s flr={collisions} "
            f"tr={self.tr_succ}/{self.tr_ep} stages={stages}",
            flush=True,
        )
        self.tr_ep = 0
        self.tr_succ = 0
        score = (sr, mean_ret)
        if score > self.best_score:
            self.best_score = score
            self.model.save(self.out_dir / "best_model.zip")
        self.model.save(self.out_dir / "latest_model.zip")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--algo", choices=("sac", "ppo"), default="sac")
    p.add_argument("--obs-mode", choices=("dict", "flat"), default=None)
    p.add_argument("--action-mode", choices=("ee_delta", "joint_delta"), default="ee_delta")
    p.add_argument("--steps", type=int, default=600_000)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--curriculum", type=float, default=1.0)
    p.add_argument("--reverse-prob", type=float, default=0.40)
    p.add_argument("--reverse-prob-end", type=float, default=None)
    p.add_argument("--reverse-anneal-steps", type=int, default=0)
    p.add_argument("--reverse-mode", choices=("mix", "release", "carry"), default="mix")
    p.add_argument("--eval-reverse-prob", type=float, default=0.0)
    p.add_argument("--eval-curriculum", type=float, default=None)
    p.add_argument("--train-duration", type=float, default=24.0)
    p.add_argument("--eval-duration", type=float, default=30.0)
    p.add_argument("--eval-freq", type=int, default=50_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--xy-noise", type=float, default=0.0)
    p.add_argument("--obs-delay", type=int, default=0)
    p.add_argument("--obs-delay-max", type=int, default=0)
    p.add_argument("--cam-stride-max", type=int, default=1)
    p.add_argument("--occlusion-prob", type=float, default=0.0)
    p.add_argument("--parallax-scale", type=float, default=0.0)
    p.add_argument("--q-noise", type=float, default=0.0)
    p.add_argument("--domain-rand", action="store_true")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--sac-ent-coef", default="auto", help="SAC entropy coef ('auto' or float e.g. '0.015')")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--buffer-size", type=int, default=600_000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--grad-steps", type=int, default=8)
    p.add_argument("--learning-starts", type=int, default=5_000)
    p.add_argument("--floor-col-pen", type=float, default=-0.40)
    p.add_argument("--slide-weight", type=float, default=-30.0)
    p.add_argument("--save-replay-buffer", action="store_true")
    p.add_argument("--load-replay-buffer", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=Path, default=None)
    args = p.parse_args()

    obs_mode = args.obs_mode if args.obs_mode is not None else ("dict" if args.algo == "sac" else "flat")
    rev_end = args.reverse_prob if args.reverse_prob_end is None else args.reverse_prob_end
    delay_max = max(args.obs_delay, args.obs_delay_max)

    out_dir = ROOT / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_cur = args.curriculum if args.eval_curriculum is None else args.eval_curriculum

    meta = {
        "run_name": args.run_name,
        "algo": args.algo,
        "obs_mode": obs_mode,
        "action_mode": args.action_mode,
        "steps": args.steps,
        "n_envs": args.n_envs,
        "curriculum": args.curriculum,
        "eval_curriculum": eval_cur,
        "reverse_prob_start": args.reverse_prob,
        "reverse_prob_end": rev_end,
        "reverse_anneal_steps": args.reverse_anneal_steps,
        "train_duration_s": args.train_duration,
        "xy_noise_std_m": args.xy_noise,
        "obs_delay_steps": args.obs_delay,
        "obs_delay_max": delay_max,
        "camera_stride_max": args.cam_stride_max,
        "occlusion_prob": args.occlusion_prob,
        "parallax_scale": args.parallax_scale,
        "q_noise_std_rad": args.q_noise,
        "domain_rand": args.domain_rand,
        "lr": args.lr,
        "gamma": args.gamma,
        "floor_col_pen": args.floor_col_pen,
        "slide_weight": args.slide_weight,
        "buffer_size": args.buffer_size,
        "batch_size": args.batch_size,
        "grad_steps": args.grad_steps,
        "seed": args.seed,
        "resume": str(args.resume) if args.resume else None,
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2))

    device = args.device
    if device == "auto":
        device = "cuda" if (args.algo == "sac" and torch.cuda.is_available()) else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)

    env_fns = [
        make_env_fn(
            action_mode=args.action_mode,
            obs_mode=obs_mode,
            vision_mode="exact_xy",
            curriculum_scale=args.curriculum,
            reverse_prob=args.reverse_prob,
            reverse_mode=args.reverse_mode,
            episode_duration_s=args.train_duration,
            xy_noise_std_m=args.xy_noise,
            obs_delay_steps=args.obs_delay,
            obs_delay_max=delay_max,
            camera_stride_max=args.cam_stride_max,
            occlusion_prob=args.occlusion_prob,
            parallax_scale=args.parallax_scale,
            q_noise_std_rad=args.q_noise,
            domain_rand=args.domain_rand,
            floor_collision_pen=args.floor_col_pen,
            ungrasped_slide_weight=args.slide_weight,
            seed=args.seed,
            rank=i,
        )
        for i in range(args.n_envs)
    ]
    venv = SubprocVecEnv(env_fns, start_method="fork")

    try:
        if args.resume is not None:
            cls = SAC if args.algo == "sac" else PPO
            model = cls.load(
                args.resume,
                env=venv,
                device=device,
                custom_objects={"learning_rate": args.lr},
            )
            if args.algo == "sac":
                model.gradient_steps = args.grad_steps
                model.batch_size = args.batch_size
                model.learning_starts = args.learning_starts
                model.gamma = args.gamma
                if args.sac_ent_coef != "auto":
                    ec = float(args.sac_ent_coef)
                    model.ent_coef = ec
                    model.ent_coef_optimizer = None
                    model.log_ent_coef = None
                    model.ent_coef_tensor = torch.tensor(ec, device=model.device)
            else:
                model.ent_coef = args.ent_coef
            if args.algo == "sac" and args.load_replay_buffer is not None:
                model.load_replay_buffer(args.load_replay_buffer)
                print(f"Loaded SAC replay buffer ({model.replay_buffer.size()} transitions) from {args.load_replay_buffer}", flush=True)
            print(f"Resumed {args.algo.upper()} ({obs_mode}) from {args.resume} on {device}", flush=True)
        else:
            if args.algo == "sac":
                policy_cls = AsymmetricSACPolicy if obs_mode == "dict" else "MlpPolicy"
                model = SAC(
                    policy_cls,
                    venv,
                    learning_rate=args.lr,
                    buffer_size=args.buffer_size,
                    learning_starts=args.learning_starts,
                    batch_size=args.batch_size,
                    gamma=args.gamma,
                    tau=0.005,
                    train_freq=1,
                    gradient_steps=args.grad_steps,
                    ent_coef="auto",
                    policy_kwargs={"net_arch": {"pi": [256, 256], "qf": [256, 256]}},
                    seed=args.seed,
                    device=device,
                    verbose=0,
                )
            else:
                model = PPO(
                    "MlpPolicy",
                    venv,
                    learning_rate=args.lr,
                    n_steps=512,
                    batch_size=256,
                    n_epochs=10,
                    gamma=args.gamma,
                    gae_lambda=0.95,
                    clip_range=0.2,
                    ent_coef=args.ent_coef,
                    policy_kwargs={"net_arch": dict(pi=[256, 256], vf=[256, 256]), "log_std_init": -0.5},
                    seed=args.seed,
                    device=device,
                    verbose=0,
                )
            print(
                f"Started new {args.algo.upper()} ({obs_mode}, {args.action_mode}, cur={args.curriculum}, "
                f"rev={args.reverse_prob}->{rev_end}, gamma={args.gamma}) on {device}",
                flush=True,
            )

        cb = EvalAndAnnealCallback(
            out_dir=out_dir,
            action_mode=args.action_mode,
            obs_mode=obs_mode,
            eval_freq=args.eval_freq,
            eval_episodes=args.eval_episodes,
            eval_curriculum=eval_cur,
            eval_duration_s=args.eval_duration,
            reverse_prob_start=args.reverse_prob,
            reverse_prob_end=rev_end,
            reverse_anneal_steps=args.reverse_anneal_steps,
            eval_reverse_prob=args.eval_reverse_prob,
            eval_reverse_mode=args.reverse_mode,
            xy_noise_std_m=args.xy_noise,
            obs_delay_steps=args.obs_delay,
            obs_delay_max=delay_max,
            camera_stride_max=args.cam_stride_max,
            occlusion_prob=args.occlusion_prob,
            parallax_scale=args.parallax_scale,
            q_noise_std_rad=args.q_noise,
            floor_collision_pen=args.floor_col_pen,
            ungrasped_slide_weight=args.slide_weight,
        )
        model.learn(total_timesteps=args.steps, callback=cb, reset_num_timesteps=True)
        cb._run_eval()
        model.save(out_dir / "final_model.zip")
        if args.algo == "sac" and args.save_replay_buffer:
            model.save_replay_buffer(out_dir / "replay_buffer.pkl")
            print(f"Saved replay buffer ({model.replay_buffer.size()} transitions) to {out_dir / 'replay_buffer.pkl'}", flush=True)
        print(f"Finished training. Best score: {cb.best_score}", flush=True)
    finally:
        venv.close()


if __name__ == "__main__":
    main()
