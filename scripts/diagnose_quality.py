#!/usr/bin/env python3
"""Deep contact, pocket-depth (cLocZ), drag (preG/G2L), and lift quality auditor for V4 models."""
import argparse
import sys
from pathlib import Path
import numpy as np
from stable_baselines3 import SAC

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.env import PickPlaceEnv


def audit(
    model_path: Path,
    seeds: list[int],
    curriculum: float = 1.0,
    vision_mode: str = "exact_xy",
    xy_noise: float = 0.0,
    obs_delay: int = 0,
    obs_delay_max: int = 0,
    cam_stride_max: int = 1,
    q_noise: float = 0.0,
    parallax: float = 0.0,
    occlusion: float = 0.0,
):
    model = SAC.load(model_path, device="cpu")
    env = PickPlaceEnv(
        action_mode="ee_delta",
        obs_mode="dict",
        vision_mode=vision_mode,
        curriculum_scale=curriculum,
        reverse_prob=0.0,
        episode_duration_s=30.0,
        xy_noise_std_m=xy_noise,
        obs_delay_steps=obs_delay,
        obs_delay_max=max(obs_delay, obs_delay_max),
        camera_stride_max=cam_stride_max,
        q_noise_std_rad=q_noise,
        parallax_scale=parallax,
        occlusion_prob=occlusion,
    )
    succ = 0
    all_drag, all_preg, all_g2l, all_z, all_cloc_z, all_jaw_c, all_flr, all_drops, all_t = [], [], [], [], [], [], [], [], []
    print(f"=== AUDIT {model_path.name} ({vision_mode}, cur={curriculum}, n={len(seeds)}) ===")
    print(f"{'seed':>5} {'yaw':>6} {'OK':>3} {'stg':>8} {'t':>5} {'maxZ':>5} {'drag':>5} {'preG':>5} {'G2L':>5} {'cLocZ':>6} {'jawC':>5} {'pitC':>5} {'flr':>3} {'drp':>3} {'mgn':>5} {'1stGeom'}")
    try:
        for sd in seeds:
            obs, info = env.reset(seed=sd)
            yaw_deg = np.rad2deg(info["initial"]["yaw"])
            yaw_mod = ((yaw_deg + 45.0) % 90.0) - 45.0
            max_z = 0.0
            first_c = None
            pre_g_drag = None
            g2l_drag = None
            lifted_drag = None
            while True:
                act, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(act)
                st = env.last_state
                max_z = max(max_z, st.clearance * 1000.0)

                if first_c is None and st.robot_contact:
                    gpos = env.data.xpos[env.gripper_bid]
                    gmat = env.data.xmat[env.gripper_bid].reshape(3, 3)
                    cloc = gmat.T @ (st.cube_xyz - gpos)
                    _, ee_app, _, _ = env.kin.fk(env.data.qpos[:5])
                    pitch_deg = float(np.rad2deg(np.arcsin(np.clip(-ee_app[2], -1.0, 1.0))))
                    gname = "?"
                    for ci in range(int(env.data.ncon)):
                        c = env.data.contact[ci]
                        if c.dist <= 1e-4 and c.efc_address >= 0:
                            if c.geom1 == env.cube_gid and env.robot_mask[c.geom2]:
                                gname = env.model.geom(c.geom2).name
                                break
                            if c.geom2 == env.cube_gid and env.robot_mask[c.geom1]:
                                gname = env.model.geom(c.geom1).name
                                break
                    first_c = (cloc[2] * 1000.0, st.jaw_angle, pitch_deg, gname)

                if pre_g_drag is None and st.fixed_contact and st.moving_contact:
                    pre_g_drag = env.metrics.floor_drag_dist * 1000.0
                if lifted_drag is None and env.metrics.has_valid_lift:
                    lifted_drag = env.metrics.floor_drag_dist * 1000.0
                    g2l_drag = lifted_drag - (0.0 if pre_g_drag is None else pre_g_drag)

                if term or trunc:
                    ok = info["is_success"]
                    succ += int(ok)
                    drag = info["floor_drag_mm"]
                    pg = 0.0 if pre_g_drag is None else pre_g_drag
                    gl = 0.0 if g2l_drag is None else g2l_drag
                    cz = first_c[0] if first_c else float("nan")
                    jc = first_c[1] if first_c else float("nan")
                    pc = first_c[2] if first_c else float("nan")
                    gn = first_c[3] if first_c else "none"
                    mgn = -99.0 if info["hold_min_margin_m"] is None else info["hold_min_margin_m"] * 1000.0
                    print(
                        f"{sd:5d} {yaw_mod:+6.1f} {'YES' if ok else ' NO':>3} {info['stage']:>8} "
                        f"{info['elapsed_s']:5.2f} {max_z:5.1f} {drag:5.1f} {pg:5.1f} {gl:5.1f} "
                        f"{cz:+6.1f} {jc:5.2f} {pc:5.1f} {info['floor_collisions']:3d} {info['drops']:3d} {mgn:5.1f} {gn}"
                    )
                    all_drag.append(drag); all_preg.append(pg); all_g2l.append(gl); all_z.append(max_z)
                    if np.isfinite(cz):
                        all_cloc_z.append(cz); all_jaw_c.append(jc)
                    all_flr.append(info["floor_collisions"]); all_drops.append(info["drops"])
                    if ok:
                        all_t.append(info["elapsed_s"])
                    break
    finally:
        env.close()

    print("-" * 108)
    print(
        f"SUMMARY: SR={succ}/{len(seeds)} ({100*succ/len(seeds):.1f}%) | "
        f"drag={np.mean(all_drag):.1f}mm (max {np.max(all_drag):.1f}, preG={np.mean(all_preg):.1f}, G2L={np.mean(all_g2l):.1f}) | "
        f"maxZ={np.mean(all_z):.1f}mm (min {np.min(all_z):.1f}) | "
        f"cLocZ={np.mean(all_cloc_z):+.1f}mm (min {np.min(all_cloc_z):+.1f}, max {np.max(all_cloc_z):+.1f}) | "
        f"jawC={np.mean(all_jaw_c):.2f} | flr={np.mean(all_flr):.2f} (tot {sum(all_flr)}) | drops={sum(all_drops)} | "
        f"t={np.mean(all_t) if all_t else 0:.2f}s"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--start-seed", type=int, default=10000)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--cur", type=float, default=1.0)
    ap.add_argument("--vision", default="exact_xy", choices=("exact_xy", "rgb"))
    ap.add_argument("--xy-noise", type=float, default=0.0)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--delay-max", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--q-noise", type=float, default=0.0)
    ap.add_argument("--parallax", type=float, default=0.0)
    ap.add_argument("--occ", type=float, default=0.0)
    a = ap.parse_args()
    audit(a.model, list(range(a.start_seed, a.start_seed + a.n)), a.cur, a.vision, a.xy_noise, a.delay, a.delay_max, a.stride, a.q_noise, a.parallax, a.occ)
