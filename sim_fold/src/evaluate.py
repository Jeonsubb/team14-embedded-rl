"""V2 Deterministic evaluation, official Seed 0-9 testing, anti-drag reporting, and dual-view video recording."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from gymnasium import spaces
import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import PPO, SAC

from . import asymmetric_policy  # noqa: F401
from .env import PickPlaceEnv


def _annotate_frame(top: np.ndarray, side: np.ndarray, text_lines: list[str]) -> np.ndarray:
    canvas = np.concatenate([top, side], axis=1)
    bar_h = 84
    bar = np.zeros((bar_h, canvas.shape[1], 3), dtype=np.uint8)
    bar[:] = (24, 24, 28)
    for i, line in enumerate(text_lines):
        cv2.putText(
            bar, line, (16, 26 + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 1, cv2.LINE_AA,
        )
    cv2.putText(canvas, "TOP VIEW", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 100), 2, cv2.LINE_AA)
    cv2.putText(canvas, "SIDE VIEW", (top.shape[1] + 14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 100), 2, cv2.LINE_AA)
    return np.concatenate([canvas, bar], axis=0)


def _summary_frame(width: int, height: int, rows: list[dict]) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (20, 22, 26)
    succ = sum(int(r["is_success"]) for r in rows)
    cv2.putText(
        frame,
        f"OFFICIAL EVALUATION SUMMARY (V2): {succ}/{len(rows)} ({100.0 * succ / max(len(rows), 1):.1f}%)",
        (40, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (100, 255, 140), 2, cv2.LINE_AA,
    )
    y = 100
    for idx, r in enumerate(rows):
        color = (110, 245, 140) if r["is_success"] else (110, 120, 255)
        init = r["initial"]
        margin_s = f"{r['hold_min_margin_m']*1000:.1f}mm" if r["hold_min_margin_m"] is not None else "-"
        line = (
            f"Trial {idx+1:2d} | Seed {r['seed']:5d} | "
            f"Start=({init['x']*1000:5.1f},{init['y']*1000:+5.1f}mm,{np.rad2deg(init['yaw']):+6.1f}deg) | "
            f"{'PASS' if r['is_success'] else 'FAIL':4s} | t={r['elapsed_s']:5.2f}s | "
            f"drag={r['floor_drag_mm']:4.1f}mm | z={r['max_clearance_mm']:4.1f}mm | m={margin_s}"
        )
        cv2.putText(frame, line, (28, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)
        y += 38
    return frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--algo", choices=("sac", "ppo"), default="sac")
    p.add_argument("--action-mode", choices=("ee_delta", "joint_delta"), default="ee_delta")
    p.add_argument("--vision", choices=("exact_xy", "rgb"), default="exact_xy")
    p.add_argument("--suite", choices=("dev", "submission"), default="dev")
    p.add_argument("--count", type=int, default=None)
    p.add_argument("--curriculum", type=float, default=1.0)
    p.add_argument("--xy-noise", type=float, default=0.0)
    p.add_argument("--obs-delay", type=int, default=0)
    p.add_argument("--obs-delay-max", type=int, default=0)
    p.add_argument("--cam-stride-max", type=int, default=1)
    p.add_argument("--q-noise", type=float, default=0.0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--record", type=Path, default=None)
    p.add_argument("--snapshots", type=Path, default=None)
    args = p.parse_args()

    cls = SAC if args.algo == "sac" else PPO
    model = cls.load(args.model, device="cpu")
    obs_mode = "dict" if isinstance(model.observation_space, spaces.Dict) else "flat"

    if args.suite == "submission":
        seeds = list(range(10 if args.count is None else args.count))
        curriculum = 1.0
    else:
        n = 20 if args.count is None else args.count
        seeds = [10000 + i for i in range(n)]
        curriculum = args.curriculum

    env = PickPlaceEnv(
        action_mode=args.action_mode,
        obs_mode=obs_mode,
        vision_mode=args.vision,
        curriculum_scale=curriculum,
        episode_duration_s=30.0,
        xy_noise_std_m=args.xy_noise,
        obs_delay_steps=args.obs_delay,
        obs_delay_max=max(args.obs_delay, args.obs_delay_max),
        camera_stride_max=args.cam_stride_max,
        q_noise_std_rad=args.q_noise,
    )

    writer = None
    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(args.record), fps=int(round(env.hz)), codec="libx264", quality=8)
    if args.snapshots is not None:
        args.snapshots.mkdir(parents=True, exist_ok=True)

    rows = []
    frame_h = frame_w = None
    try:
        for idx, seed in enumerate(seeds):
            obs, info = env.reset(seed=seed)
            ep_ret = 0.0
            max_clr = 0.0
            pitches = []
            step = 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(action)
                ep_ret += float(r)
                max_clr = max(max_clr, info["clearance_m"])
                _, app, _, _ = env.kin.fk(env.data.qpos[:5])
                pitches.append(float(np.rad2deg(np.arcsin(np.clip(-app[2], -1.0, 1.0)))))
                step += 1

                if writer is not None or (args.snapshots is not None and idx == 0 and step in (1, 40, 80, 120, 160, 200, 240)):
                    top = env.render(camera="top_view", width=640, height=480)
                    side = env.render(camera="side_view", width=640, height=480)
                    lines = [
                        f"Trial {idx+1}/{len(seeds)} | Seed {seed} | Time: {info['elapsed_s']:5.2f}s / 30.00s | Stage: {info['stage'].upper()} | Drag: {info['floor_drag_mm']:4.1f}mm",
                        f"Hold: {info['hold_elapsed_s']:.2f}s / 2.00s | Cube Z-clr: {info['clearance_m']*1000:5.1f}mm | Overhang: {info['overhang_m']*1000:4.1f}mm | Grip: {env.data.qpos[5]:.2f}rad",
                    ]
                    frame = _annotate_frame(top, side, lines)
                    frame_h, frame_w = frame.shape[:2]
                    if writer is not None:
                        writer.append_data(frame)
                    if args.snapshots is not None and idx == 0 and step in (1, 40, 80, 120, 160, 200, 240):
                        imageio.imwrite(str(args.snapshots / f"ep0_step{step:03d}.png"), frame)

                if term or trunc:
                    if writer is not None:
                        for _ in range(8):
                            writer.append_data(frame)
                    row = {
                        "trial": idx + 1,
                        "seed": seed,
                        "is_success": bool(info["is_success"]),
                        "stage": info["stage"],
                        "reason": info["reason"],
                        "elapsed_s": round(float(info["elapsed_s"]), 3),
                        "return": round(ep_ret, 2),
                        "floor_drag_mm": round(float(info["floor_drag_mm"]), 2),
                        "first_lift_disp_mm": None if info["first_lift_disp_mm"] is None else round(float(info["first_lift_disp_mm"]), 2),
                        "max_clearance_mm": round(max_clr * 1000.0, 2),
                        "final_overhang_mm": round(info["overhang_m"] * 1000.0, 2),
                        "hold_min_margin_m": info["hold_min_margin_m"],
                        "max_carry_dist_m": round(info["max_carry_dist_m"], 4),
                        "mean_pitch_deg": round(float(np.mean(pitches)), 1) if pitches else None,
                        "drops": info["drops"],
                        "floor_collisions": info["floor_collisions"],
                        "initial": info["initial"],
                    }
                    rows.append(row)
                    print(
                        f"Trial {idx+1:2d} seed={seed:5d} | {'PASS' if row['is_success'] else 'FAIL'} | "
                        f"stage={row['stage']:8s} | t={row['elapsed_s']:5.2f}s | drag={row['floor_drag_mm']:4.1f}mm | "
                        f"max_z={row['max_clearance_mm']:5.1f}mm | ov={row['final_overhang_mm']:4.1f}mm | "
                        f"pitch={row['mean_pitch_deg']}deg | flr={row['floor_collisions']}",
                        flush=True,
                    )
                    break

        if writer is not None and frame_h is not None:
            summary = _summary_frame(frame_w, frame_h, rows)
            for _ in range(int(round(env.hz * 4.0))):
                writer.append_data(summary)
    finally:
        env.close()
        if writer is not None:
            writer.close()

    succ = sum(int(r["is_success"]) for r in rows)
    mean_drag = float(np.mean([r["floor_drag_mm"] for r in rows])) if rows else 0.0
    mean_z = float(np.mean([r["max_clearance_mm"] for r in rows])) if rows else 0.0
    mean_flr = float(np.mean([r["floor_collisions"] for r in rows])) if rows else 0.0
    summary_obj = {
        "model": str(args.model),
        "algo": args.algo,
        "obs_mode": obs_mode,
        "action_mode": args.action_mode,
        "vision": args.vision,
        "suite": args.suite,
        "successes": succ,
        "episodes": len(rows),
        "success_rate": succ / max(len(rows), 1),
        "mean_floor_drag_mm": round(mean_drag, 2),
        "mean_max_clearance_mm": round(mean_z, 2),
        "mean_floor_collisions": round(mean_flr, 2),
        "trials": rows,
    }
    print(
        f"\nTOTAL: {succ}/{len(rows)} ({100.0 * succ / max(len(rows), 1):.1f}%) | "
        f"mean_drag={mean_drag:.1f}mm | mean_max_z={mean_z:.1f}mm | mean_flr={mean_flr:.1f}",
        flush=True,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary_obj, indent=2))


if __name__ == "__main__":
    main()
