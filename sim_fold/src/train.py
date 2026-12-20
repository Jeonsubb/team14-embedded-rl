"""V2 Parallel Asymmetric SAC / PPO trainer with smooth annealing, slow-Jetson DR, and drag/lift telemetry."""
from __future__ import annotations

import argparse
import json
import os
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
    dr_level: int,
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
            dr_level=dr_level,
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
        dr_scale_start: float = 1.0,
        dr_anneal_steps: int = 0,
    ):
        super().__init__()
        self.dr_scale_start = float(dr_scale_start)
        self.dr_anneal_steps = int(dr_anneal_steps)
        self.cur_dr_scale = float(dr_scale_start)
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

    def _on_training_start(self) -> None:
        if self.dr_anneal_steps > 0 or self.dr_scale_start < 1.0:
            self.training_env.env_method("set_dr_scale", self.cur_dr_scale)

    def _on_step(self) -> bool:
        if self.dr_anneal_steps > 0 and self.cur_dr_scale < 1.0:
            frac = min(1.0, self.num_timesteps / float(self.dr_anneal_steps))
            new_k = self.dr_scale_start + frac * (1.0 - self.dr_scale_start)
            if new_k - self.cur_dr_scale > 0.01 or frac >= 1.0:
                self.cur_dr_scale = float(new_k)
                self.training_env.env_method("set_dr_scale", self.cur_dr_scale)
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
            # EVAL_DR=1: 평가에도 물리 무작위화(실물 동작 지연·유격 포함, dr_level 2 전체 크기)를 넣는다 (학습 중 평가가 실물 조건 성능을 보이게)
            domain_rand=os.environ.get("EVAL_DR", "0") == "1",
            dr_level=2,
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
            f"[step={self.num_timesteps:7d} | {elapsed:5.1f}s | {sps:4.0f} sps | rev={self.cur_reverse_prob:.2f} dr={self.cur_dr_scale:.2f}] "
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
        self.model.save(self.out_dir / f"ckpt_{self.num_timesteps}.zip")  # 실물 맞춤 실험: 평가마다 체크포인트를 남겨 나중에 고른다


_BC_REF: dict = {}


def _install_bc_anchor(model, bc_w: float) -> None:
    """이어 학습 붕괴 방지: 정책 손실에 '불러온 정책의 결정적 동작과의 거리'를 더한다 (TD3+BC 방식).
    가중치는 Q 크기에 맞춰 bc_w * mean|Q| * MSE. 기준 정책은 모듈 변수에 두어 model.save()에 섞이지 않게 한다."""
    import copy
    import torch.nn.functional as F
    from stable_baselines3.common.utils import polyak_update

    ref = copy.deepcopy(model.actor).eval()
    for p_ in ref.parameters():
        p_.requires_grad_(False)
    _BC_REF["actor"] = ref
    _BC_REF["w"] = float(bc_w)
    _thr = os.environ.get("BC_EDGE_Y_NORM")
    _BC_REF["edge_thr"] = float(_thr) if _thr else None
    if _thr:
        print(f"BC anchor skipped where cube_y_norm <= {_thr}", flush=True)
    _BC_REF["rel_free"] = bool(int(os.environ.get("BC_RELEASED_FREE", "0")))
    _BC_REF["fold_teacher"] = os.environ.get("BC_FOLD_TEACHER", "0") == "1"
    if _BC_REF["fold_teacher"]:
        print("BC target in folded region = teacher (move EE toward ready EE pose/pitch, open gripper)", flush=True)
    _fthr = os.environ.get("BC_FOLD_LIFT_NORM")
    _BC_REF["fold_thr"] = float(_fthr) if _fthr else None
    if _fthr:
        print(f"BC anchor skipped where shoulder_lift norm <= {_fthr} (folded region)", flush=True)
    _zthr = os.environ.get("BC_HIGHZ_NORM")
    _BC_REF["highz_thr"] = float(_zthr) if _zthr else None
    if _zthr:
        print(f"BC anchor skipped where ee_norm_z >= {_zthr}", flush=True)

    def _train_bc(self, gradient_steps: int, batch_size: int = 64) -> None:
        th = torch
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)
        ent_coef_losses, ent_coefs, actor_losses, critic_losses, bc_losses = [], [], [], [], []
        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)
            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()
            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values
            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            mu = self.actor(replay_data.observations, deterministic=True)
            with th.no_grad():
                mu_ref = _BC_REF["actor"](replay_data.observations, deterministic=True)
                q_scale = min_qf_pi.abs().mean().detach()
            if _BC_REF.get("fold_teacher"):
                # 접힌 구간(actor obs 1 = shoulder_lift 정규화 <= -1.05) 표본의 BC 목표는 기준 동작(teacher):
                # 집게를 준비 자세의 집게 위치(0.2916, 0.0043, 0.0776) m·각도 0.61 rad 쪽으로 옮기고 집게를 연다 (관측만으로 계산, 큐브와 무관)
                with th.no_grad():
                    ao = replay_data.observations["actor"]
                    lo = th.tensor([0.210, -0.110, 0.0095], dtype=ao.dtype); hi = th.tensor([0.425, 0.110, 0.145], dtype=ao.dtype)
                    ee = lo + (ao[:, 18:21] + 1.0) * 0.5 * (hi - lo)
                    pitch = th.asin(th.clamp(-ao[:, 23], -1.0, 1.0))
                    tgt = th.tensor([0.2916, 0.0043, 0.0776], dtype=ao.dtype)
                    t_act = th.cat([th.clamp((tgt - ee) / 0.006, -1.0, 1.0), th.clamp((0.61 - pitch) / 0.040, -1.0, 1.0).unsqueeze(1),
                                    th.ones_like(pitch).unsqueeze(1)], dim=1)
                    fm = (ao[:, 1] <= -1.05).unsqueeze(1)
                    mu_ref = th.where(fm, t_act, mu_ref)
            keep = None
            if _BC_REF.get("edge_thr") is not None:
                # 큐브가 -y 가장자리(actor obs 31 = cube_xy_norm y)인 표본은 기준 정책에 붙잡지 않는다 (그 자리 약점을 고치게 둠)
                keep = (replay_data.observations["actor"][:, 31] > _BC_REF["edge_thr"]).float().unsqueeze(1)
            if _BC_REF.get("highz_thr") is not None:
                # 집게가 높이 올라간 표본(actor obs 20 = ee_norm z)은 붙잡지 않는다: 큐브 위에서 머뭇거리는 원래 행동을 높이 감점으로 고치게 둠
                kz = (replay_data.observations["actor"][:, 20] < _BC_REF["highz_thr"]).float().unsqueeze(1)
                keep = kz if keep is None else keep * kz
            if _BC_REF.get("fold_thr") is not None:
                # 접힌 자세 구간(actor obs 1 = shoulder_lift 정규화가 낮음) 표본은 붙잡지 않는다: 원래 정책은 이 자세를 본 적이 없어 행동이 틀림
                kf = (replay_data.observations["actor"][:, 1] > _BC_REF["fold_thr"]).float().unsqueeze(1)
                keep = kf if keep is None else keep * kf
            if _BC_REF.get("rel_free"):
                # 큐브가 목표 안(obs 42 = 목표 안 여유 > 0)이고 집게가 열린(obs 5 = 집게 정규화 > 0.2) 놓은 뒤 표본은 붙잡지 않는다
                kr = 1.0 - ((replay_data.observations["actor"][:, 42] > 0.0) & (replay_data.observations["actor"][:, 5] > 0.2)).float().unsqueeze(1)
                keep = kr if keep is None else keep * kr
            if keep is not None:
                bc_loss = (((mu - mu_ref) ** 2).mean(dim=1, keepdim=True) * keep).mean()
            else:
                bc_loss = F.mse_loss(mu, mu_ref)
            bc_losses.append(bc_loss.item())
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean() + _BC_REF["w"] * q_scale * bc_loss
            actor_losses.append(actor_loss.item())
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/bc_loss", np.mean(bc_losses))

    SAC.train = _train_bc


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
    p.add_argument("--dr-level", type=int, default=2, help="1: contact/friction/mass/speed DR, 2: + Lab 410 servo/board/encoder DR")
    p.add_argument("--dr-scale-start", type=float, default=1.0, help="initial magnitude of the level-2 DR (annealed to 1.0)")
    p.add_argument("--dr-anneal-steps", type=int, default=0)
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
        "dr_level": args.dr_level,
        "dr_scale_start": args.dr_scale_start,
        "dr_anneal_steps": args.dr_anneal_steps,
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
            dr_level=args.dr_level,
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
            if args.algo == "sac" and os.environ.get("WARMUP_WITH_POLICY", "0") == "1":
                # 이어 학습 첫 learning_starts 스텝을 무작위 동작 대신 불러온 정책의 확률적 동작으로 모은다
                # (무작위 동작 1만 스텝으로 Q 함수부터 흔들려 5만 스텝 평가가 0~10%로 떨어졌음).
                # model.save()가 인스턴스 속성을 pickle하므로 클래스 쪽을 바꾼다.
                from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm as _OPA
                def _sample_policy(self, learning_starts, action_noise=None, n_envs=1):
                    return _OPA._sample_action(self, 0, action_noise, n_envs)
                SAC._sample_action = _sample_policy
                print("Warm-up transitions come from the loaded policy (WARMUP_WITH_POLICY=1)", flush=True)
            _bc_w = float(os.environ.get("BC_W", "0"))
            if args.algo == "sac" and _bc_w > 0.0:
                _install_bc_anchor(model, _bc_w)
                print(f"Actor anchored to the loaded policy (TD3+BC style, BC_W={_bc_w})", flush=True)
            _freeze = int(os.environ.get("ACTOR_FREEZE_STEPS", "0"))
            if args.algo == "sac" and _freeze > 0:
                # 처음 _freeze 스텝 동안은 Q 함수만 새 조건(유격·가림)에 맞추고 정책과 엔트로피 계수는 고정한다
                # (torch 옵티마이저는 state_dict로 저장되므로 step을 바꿔도 저장에 영향 없음)
                _clock = {"m": model}
                def _gate(opt):
                    _step = opt.step
                    def _gated(*a, **k):
                        if _clock["m"].num_timesteps < _freeze:
                            return None
                        return _step(*a, **k)
                    opt.step = _gated
                _gate(model.actor.optimizer)
                if getattr(model, "ent_coef_optimizer", None) is not None:
                    _gate(model.ent_coef_optimizer)
                print(f"Actor and entropy coefficient frozen for the first {_freeze} steps (ACTOR_FREEZE_STEPS)", flush=True)
            # SAC.load()는 _setup_model()에서 체크포인트에 저장된 시드로 난수와 환경 시드를 다시 맞춘다.
            # 그대로 두면 같은 체크포인트에서 이어 학습한 실행은 --seed를 바꿔도 난수 흐름이 같다 (12-10 zpp7/zpp8 동일 로그).
            if os.environ.get("RESEED_ON_RESUME", "1") == "1":
                model.seed = args.seed
                model.set_random_seed(args.seed)
                print(f"Reseeded resumed model with --seed {args.seed}", flush=True)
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
            dr_scale_start=args.dr_scale_start,
            dr_anneal_steps=args.dr_anneal_steps,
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
