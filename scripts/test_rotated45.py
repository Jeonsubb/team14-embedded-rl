#!/usr/bin/env python3
"""Targeted multi-position x multi-angle (45-deg arm-relative focus) stress test & RGB dual-view recorder."""
import argparse
import sys
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import SAC

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.env import PickPlaceEnv


POSITIONS = [
    ("BL", 0.270, +0.060),
    ("BC", 0.270,  0.000),
    ("BR", 0.270, -0.060),
    ("ML", 0.300, +0.060),
    ("MC", 0.300,  0.000),
    ("MR", 0.300, -0.060),
    ("FL", 0.330, +0.060),
    ("FC", 0.330,  0.000),
    ("FR", 0.330, -0.060),
]


def run_case(env: PickPlaceEnv, model: SAC, label: str, x: float, y: float, yaw_rel_deg: float, writer=None):
    arm_az = float(np.arctan2(y, x))
    yaw_world = float((arm_az + np.deg2rad(yaw_rel_deg) + np.pi) % (2.0 * np.pi) - np.pi)
    obs, _ = env.reset(seed=0, options={"placement": (x, y, yaw_world)})

    max_z = 0.0
    first_c = None
    pre_g_drag = None
    g2l_drag = None
    lifted_drag = None
    top_press_steps = 0

    while True:
        act, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        st = env.last_state
        max_z = max(max_z, st.clearance * 1000.0)
        if st.top_press:
            top_press_steps += 1
        if first_c is None and st.robot_contact:
            gpos = env.data.xpos[env.gripper_bid]
            gmat = env.data.xmat[env.gripper_bid].reshape(3, 3)
            cloc = gmat.T @ (st.cube_xyz - gpos)
            first_c = (cloc[2] * 1000.0, st.jaw_angle)
        if pre_g_drag is None and st.fixed_contact and st.moving_contact:
            pre_g_drag = env.metrics.floor_drag_dist * 1000.0
        if lifted_drag is None and env.metrics.has_valid_lift:
            lifted_drag = env.metrics.floor_drag_dist * 1000.0
            g2l_drag = lifted_drag - (0.0 if pre_g_drag is None else pre_g_drag)

        if writer is not None:
            top = env.render("top_view", 640, 480)
            side = env.render("side_view", 640, 480)
            frame = np.hstack([top, side])
            bar = np.zeros((84, frame.shape[1], 3), dtype=np.uint8)
            status = "PASS" if info["is_success"] else info["stage"].upper()
            txt1 = (
                f"{label} ({x*1000:.0f},{y*1000:+.0f}mm) yaw_rel={yaw_rel_deg:+.1f}deg (world={np.rad2deg(yaw_world):+.1f}deg) | "
                f"{status} | t={info['elapsed_s']:5.2f}s | hold={info['hold_elapsed_s']:.2f}s"
            )
            txt2 = (
                f"clr={st.clearance*1000:4.1f}mm (max {max_z:4.1f}mm) | drag={info['floor_drag_mm']:4.1f}mm | "
                f"jaw={st.jaw_angle:.2f}rad | flr={info['floor_collisions']} | drp={info['drops']} | tp={top_press_steps}"
            )
            col = (80, 240, 80) if info["is_success"] else (240, 240, 240)
            cv2.putText(bar, txt1, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2)
            cv2.putText(bar, txt2, (14, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (200, 220, 255), 2)
            writer.append_data(np.vstack([bar, frame]))

        if term or trunc:
            return {
                "label": label, "x": x, "y": y, "yaw_rel": yaw_rel_deg,
                "ok": bool(info["is_success"]), "stage": info["stage"], "t": info["elapsed_s"],
                "max_z": max_z, "drag": info["floor_drag_mm"],
                "pre_g": 0.0 if pre_g_drag is None else pre_g_drag,
                "g2l": 0.0 if g2l_drag is None else g2l_drag,
                "cloc_z": first_c[0] if first_c else float("nan"),
                "jaw_c": first_c[1] if first_c else float("nan"),
                "flr": info["floor_collisions"], "drops": info["drops"], "tp": top_press_steps,
                "mgn": -99.0 if info["hold_min_margin_m"] is None else info["hold_min_margin_m"] * 1000.0,
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--mode", choices=("grid", "rgb45"), required=True)
    ap.add_argument("--record", type=Path, default=None)
    args = ap.parse_args()

    model = SAC.load(args.model, device="cpu")
    vision = "exact_xy" if args.mode == "grid" else "rgb"
    env = PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode=vision, curriculum_scale=1.0, reverse_prob=0.0, episode_duration_s=30.0)

    cases = []
    if args.mode == "grid":
        for lbl, x, y in POSITIONS:
            for ang in [0.0, 22.5, 40.0, 45.0, -45.0, -40.0]:
                cases.append((lbl, x, y, ang))
    else:
        for lbl, x, y in POSITIONS:
            cases.append((f"{lbl}+45", x, y, +45.0))
        for lbl, x, y in [("BL-45", 0.270, +0.060), ("MC-45", 0.300, 0.000), ("FR-45", 0.330, -0.060)]:
            cases.append((lbl, x, y, -45.0))

    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(args.record), fps=20, codec="libx264", quality=8) if args.record else None
    results = []
    print(f"=== ROTATION STRESS ({args.mode}, vision={vision}, n={len(cases)}) ===")
    print(f"{'case':>6} {'pos(mm)':>13} {'yawR':>6} {'OK':>3} {'stg':>8} {'t':>5} {'maxZ':>5} {'drag':>5} {'preG':>5} {'G2L':>5} {'cLocZ':>6} {'jawC':>5} {'flr':>3} {'drp':>3} {'tp':>2} {'mgn':>5}")
    try:
        for lbl, x, y, ang in cases:
            r = run_case(env, model, lbl, x, y, ang, writer=writer)
            results.append(r)
            print(
                f"{lbl:>6} ({x*1000:3.0f},{y*1000:+3.0f}) {ang:+6.1f} {'YES' if r['ok'] else ' NO':>3} {r['stage']:>8} "
                f"{r['t']:5.2f} {r['max_z']:5.1f} {r['drag']:5.1f} {r['pre_g']:5.1f} {r['g2l']:5.1f} "
                f"{r['cloc_z']:+6.1f} {r['jaw_c']:5.2f} {r['flr']:3d} {r['drops']:3d} {r['tp']:2d} {r['mgn']:5.1f}"
            )
    finally:
        if writer is not None:
            writer.close()
        env.close()

    ok_n = sum(r["ok"] for r in results)
    print("-" * 110)
    print(
        f"OVERALL: {ok_n}/{len(results)} ({100*ok_n/len(results):.1f}%) | "
        f"drag={np.mean([r['drag'] for r in results]):.1f}mm (max {np.max([r['drag'] for r in results]):.1f}) | "
        f"maxZ={np.mean([r['max_z'] for r in results]):.1f}mm (min {np.min([r['max_z'] for r in results]):.1f}) | "
        f"flr_tot={sum(r['flr'] for r in results)} | drops_tot={sum(r['drops'] for r in results)} | tp_tot={sum(r['tp'] for r in results)}"
    )


if __name__ == "__main__":
    main()
