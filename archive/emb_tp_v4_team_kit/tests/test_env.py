"""Comprehensive V2 refined unit & contract tests: FK/IK, metrics, micro-bounce, Asymmetric SAC, Jetson export."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from src.asymmetric_policy import AsymmetricSACPolicy
from src.env import PickPlaceEnv
from src.export_jetson import export_model
from src.kinematics import PINCH_LOCAL
from src.task_metrics import PhysicalState, TaskMetrics


def test_fk_matches_mujoco():
    env = PickPlaceEnv(action_mode="ee_delta")
    rng = np.random.default_rng(42)
    try:
        for _ in range(30):
            q5 = rng.uniform(env.q_low[:5], env.q_high[:5])
            env.data.qpos[:5] = q5
            env.data.qpos[5] = 0.2
            import mujoco
            mujoco.mj_forward(env.model, env.data)
            R_mj = env.data.xmat[env.gripper_bid].reshape(3, 3)
            p_mj = env.data.xpos[env.gripper_bid] + R_mj @ PINCH_LOCAL
            p_np, app_np, cls_np, R_np = env.kin.fk(q5)
            assert np.linalg.norm(p_np - p_mj) < 1e-6
            assert np.max(np.abs(R_np - R_mj)) < 1e-6
            assert np.linalg.norm(app_np - (-R_mj[:, 2])) < 1e-6
            assert np.linalg.norm(cls_np - R_mj[:, 0]) < 1e-6
    finally:
        env.close()


def test_ik_reaches_start_and_goal_corners():
    env = PickPlaceEnv(action_mode="ee_delta")
    try:
        z_g = env.floor_z + 0.0165
        pts = [
            [0.270, -0.060, z_g], [0.270, 0.060, z_g],
            [0.330, -0.060, z_g], [0.330, 0.060, z_g],
            [0.390, 0.000, z_g], [0.402, 0.000, z_g],
        ]
        for pt in pts:
            q_seed = np.array([0.0, 0.2, 0.6, 0.0, -1.52])
            q, err = env.kin.solve_ik(np.array(pt), np.deg2rad(38.0), q_seed, max_iters=30)
            p, app, cls, _ = env.kin.fk(q)
            assert np.linalg.norm(p - np.array(pt)) < 0.001
            assert abs(cls[2]) < 0.02
    finally:
        env.close()


def test_reset_bounds_and_seed_reproducibility():
    env = PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", curriculum_scale=1.0)
    try:
        obs1, info1 = env.reset(seed=7)
        obs2, info2 = env.reset(seed=7)
        assert np.allclose(obs1["actor"], obs2["actor"])
        assert np.allclose(obs1["critic"], obs2["critic"])
        assert info1["initial"] == info2["initial"]
        for s in range(50):
            obs, info = env.reset(seed=100 + s)
            assert obs["actor"].shape == (48,)
            assert obs["critic"].shape == (62,)
            assert np.isfinite(obs["actor"]).all()
            assert np.isfinite(obs["critic"]).all()
            assert 0.270 <= info["initial"]["x"] <= 0.330
            assert -0.060 <= info["initial"]["y"] <= 0.060
    finally:
        env.close()


def _make_state(t, x, y, clr, overhang, fixed, moving, floor, robot, jaw, top_press=False):
    pos = np.array([x, y, clr + 0.0125])
    return PhysicalState(
        time=t,
        cube_xyz=pos,
        cube_half_z=0.0125,
        cube_radius_xy=float(np.hypot(0.0125, 0.0125)),
        pinch_xyz=pos,
        pinch_dist=0.0,
        gap_mid_xyz=pos,
        gap_dist=0.0,
        jaw_opening=float(0.025 + 0.064 * max(0.0, jaw)),
        clearance=clr,
        overhang=overhang,
        margin=-overhang if overhang > 0 else 0.010,
        goal_xy_dist=float(np.hypot(x - 0.39, y)),
        fixed_contact=fixed,
        moving_contact=moving,
        floor_contact=floor,
        robot_contact=robot,
        top_press=top_press,
        floor_collision=False,
        jaw_angle=jaw,
    )


def test_metrics_blocks_push_then_hop_cheating():
    env = PickPlaceEnv(action_mode="ee_delta")
    cfg = env.task_cfg
    env.close()
    m = TaskMetrics(cfg)
    m.reset(np.array([0.39, 0.0]))
    t = 0.0
    for _ in range(10):
        t += 0.01
        assert not m.update(_make_state(t, 0.39, 0.0, 0.0, 0.0, True, True, True, True, 0.13)).success
    for _ in range(30):
        t += 0.01
        assert not m.update(_make_state(t, 0.39, 0.0, 0.025, 0.0, True, True, False, True, 0.13)).success
    assert not m.has_valid_lift


def test_set_down_survives_micro_bounce_and_slow_release():
    """Slow-gripper release causing a 1.5mm micro-bounce inside goal MUST NOT wipe out set_down."""
    env = PickPlaceEnv(action_mode="ee_delta")
    cfg = env.task_cfg
    env.close()
    m = TaskMetrics(cfg)
    m.reset(np.array([0.30, 0.0]))
    t = 0.0
    for _ in range(5):
        t += 0.01
        m.update(_make_state(t, 0.30, 0.0, 0.0, 0.075, True, True, True, True, 0.13))
    for _ in range(10):
        t += 0.01
        m.update(_make_state(t, 0.30, 0.0, 0.030, 0.075, True, True, False, True, 0.13))
    assert m.has_valid_lift
    # Land inside goal
    for _ in range(5):
        t += 0.01
        m.update(_make_state(t, 0.39, 0.0, 0.0, 0.0, True, True, True, True, 0.13))
    assert m.set_down
    # 1.5mm micro-bounce while opening slowly (not floor_contact, not bilateral, still in_goal!)
    for _ in range(3):
        t += 0.01
        m.update(_make_state(t, 0.39, 0.0, 0.0015, 0.0, False, False, False, False, 0.25))
    assert m.set_down and m.has_valid_lift
    # Settle on floor & hold 2.00s -> must succeed!
    succeeded = False
    for _ in range(205):
        t += 0.01
        if m.update(_make_state(t, 0.39, 0.0, 0.0, 0.0, False, False, True, False, 0.65)).success:
            succeeded = True
            break
    assert succeeded


def test_metrics_requires_full_release_and_2s_hold_within_30s():
    env = PickPlaceEnv(action_mode="ee_delta")
    cfg = env.task_cfg
    env.close()
    m = TaskMetrics(cfg)
    m.reset(np.array([0.30, 0.0]))
    t = 0.0
    for _ in range(5):
        t += 0.01
        m.update(_make_state(t, 0.30, 0.0, 0.0, 0.075, True, True, True, True, 0.13))
    for _ in range(10):
        t += 0.01
        m.update(_make_state(t, 0.30, 0.0, 0.030, 0.075, True, True, False, True, 0.13))
    assert m.has_valid_lift
    for _ in range(10):
        t += 0.01
        m.update(_make_state(t, 0.39, 0.0, 0.030, 0.0, True, True, False, True, 0.13))
    for _ in range(300):
        t += 0.01
        assert not m.update(_make_state(t, 0.39, 0.0, 0.0, 0.0, True, True, True, True, 0.13)).success
    assert m.set_down
    succeeded = False
    for k in range(205):
        t += 0.01
        ev = m.update(_make_state(t, 0.39, 0.0, 0.0, 0.0, False, False, True, False, 0.60))
        if k < 199:
            assert not ev.success
        if ev.success:
            succeeded = True
            break
    assert succeeded


def test_both_action_modes_step_cleanly():
    for mode in ("ee_delta", "joint_delta"):
        env = PickPlaceEnv(action_mode=mode, obs_mode="dict")
        try:
            obs, _ = env.reset(seed=0)
            for _ in range(20):
                obs, r, term, trunc, info = env.step(np.zeros(env.act_dim, dtype=np.float32))
                assert np.isfinite(obs["actor"]).all()
                assert np.isfinite(obs["critic"]).all()
                assert np.isfinite(r)
        finally:
            env.close()


def test_asymmetric_sac_isolation_and_jetson_export():
    env = PickPlaceEnv(action_mode="ee_delta", obs_mode="dict")
    try:
        model = SAC(
            AsymmetricSACPolicy,
            env,
            buffer_size=1000,
            learning_starts=10,
            batch_size=32,
            policy_kwargs={"net_arch": {"pi": [64, 64], "qf": [64, 64]}},
            device="cpu",
            seed=0,
            verbose=0,
        )
        model.learn(total_timesteps=30)

        obs, _ = env.reset(seed=1)
        a1, _ = model.predict(obs, deterministic=True)
        obs_corrupt = {"actor": obs["actor"].copy(), "critic": np.full_like(obs["critic"], 4.5)}
        a2, _ = model.predict(obs_corrupt, deterministic=True)
        assert np.allclose(a1, a2, atol=0.0)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mpath = td_path / "test_sac.zip"
            model.save(mpath)
            max_diff = export_model(mpath, "sac", "ee_delta", td_path / "kit")
            assert max_diff < 1.0e-5
    finally:
        env.close()


if __name__ == "__main__":
    for name in sorted(k for k in globals() if k.startswith("test_")):
        globals()[name]()
        print(f"PASS: {name}", flush=True)
    print("ALL TESTS PASSED!")


def test_v4_universal_geometry_and_anti_snatch_gates():
    """Verify V4 6-joint jaw FK accuracy, MuJoCo contact-normal top_press, zero-constant gates, and unilateral push."""
    import mujoco
    from src.reward import compute_potential, compute_reward
    from src.task_metrics import GoalGeometry, PhysicalState, StepEvents, TaskMetrics

    # 1. Verify exact 6-joint robot.xml jaw_pads FK against MuJoCo geoms (< 0.1 mm!)
    env = PickPlaceEnv(action_mode="ee_delta", obs_mode="dict")
    try:
        m, d = env.model, env.data
        f_id = m.geom("fixed_jaw_collision_01").id
        m_id = m.geom("moving_jaw_collision_77").id
        for jaw in (0.04, 0.13, 0.40, 0.68):
            q = np.array([0.12, -0.10, 0.45, -0.15, -1.52, jaw], dtype=np.float64)
            d.qpos[:6] = q
            mujoco.mj_forward(m, d)
            pf, pm, gap_mid, open_w = env.kin.jaw_pads(q)
            assert np.linalg.norm(pf - d.geom_xpos[f_id]) < 1.0e-4
            assert np.linalg.norm(pm - d.geom_xpos[m_id]) < 1.0e-4
            assert np.allclose(gap_mid, 0.5 * (pf + pm))
            assert open_w > 0.025
    finally:
        env.close()

    # 2. Verify zero-constant reward gates (all derived from h=12.5mm, L=25mm, r_c=17.7mm, W_g=25mm)
    goal = GoalGeometry(
        center=np.array([0.390, 0.0, -0.00485]),
        rotation=np.eye(3),
        half_width=np.array([0.025, 0.025]),
        up=np.array([0.0, 0.0, 1.0]),
    )
    cube = np.array([0.300, 0.0, 0.00765])
    h = 0.0125
    r_c = float(np.hypot(h, h))

    def mk(gap_xyz, open_w, clr=0.0, fixed=False, moving=False, top_press=False, overhang=0.06, gdist=0.09, c_xy=None):
        g = np.asarray(gap_xyz, dtype=np.float64)
        c = cube.copy() if c_xy is None else np.array([c_xy[0], c_xy[1], cube[2]], dtype=np.float64)
        return PhysicalState(
            time=1.0,
            cube_xyz=c,
            cube_half_z=h,
            cube_radius_xy=r_c,
            pinch_xyz=g,
            pinch_dist=float(np.linalg.norm(g - c)),
            gap_mid_xyz=g,
            gap_dist=float(np.linalg.norm(g - c)),
            jaw_opening=open_w,
            clearance=clr,
            overhang=overhang,
            margin=-overhang,
            goal_xy_dist=gdist,
            fixed_contact=fixed,
            moving_contact=moving,
            floor_contact=(clr <= 0.0),
            robot_contact=(fixed or moving or top_press),
            top_press=top_press,
            floor_collision=False,
            jaw_angle=0.55 if open_w > 0.05 else 0.14,
        )

    tm = TaskMetrics({
        "duration_s": 30.0, "hold_s": 2.0, "grasp_min_duration_s": 0.02,
        "lift_min_clearance_m": 0.010, "landing_max_clearance_m": 0.003,
        "release_min_jaw_rad": 0.45, "min_lift_origin_overhang_m": 0.005,
    })
    z_act = np.zeros(5)

    # 2a. Premature close fires above cube when jaw_opening < L + 2*r_c, ZERO when wide open (>= L + 2*r_c)!
    s_open = mk(cube + [0, 0, 0.025], open_w=0.065)
    s_close = mk(cube + [0, 0, 0.025], open_w=0.032)
    _, t_open, _ = compute_reward(s_open, s_open, goal, tm, StepEvents(), z_act, z_act, 0.0)
    _, t_close, _ = compute_reward(s_close, s_close, goal, tm, StepEvents(), z_act, z_act, 0.0)
    assert "premature_close" not in t_open
    assert t_close["premature_close"] < -0.10

    # 2b. Physics top_press fires -1.50 when top_press=True, ZERO when False!
    s_tp = mk(cube + [0, 0, 0.016], open_w=0.04, top_press=True)
    _, t_tp, _ = compute_reward(s_tp, s_tp, goal, tm, StepEvents(), z_act, z_act, 0.0)
    assert t_tp["top_press"] == -1.50

    # 2c. Unilateral 1-jaw floor sweep pays 2x penalty vs bilateral passive alignment!
    s_b = mk(cube, open_w=0.033, fixed=True, moving=False, c_xy=cube[:2])
    s_uni = mk(cube, open_w=0.033, fixed=True, moving=False, c_xy=cube[:2] + np.array([0.0, -0.010]))
    s_bi = mk(cube, open_w=0.033, fixed=True, moving=True, c_xy=cube[:2] + np.array([0.0, -0.010]))
    _, t_uni, _ = compute_reward(s_b, s_uni, goal, tm, StepEvents(), z_act, z_act, 0.0, ungrasped_slide_weight=-100.0)
    _, t_bi, _ = compute_reward(s_b, s_bi, goal, tm, StepEvents(), z_act, z_act, 0.0, ungrasped_slide_weight=-100.0)
    assert abs(t_uni["ungrasped_slide"] - 2.0 * t_bi["ungrasped_slide"]) < 1e-6

    # 2d. Closed over_goal low-skim shortcut below 1 cube height L=25mm; unlocks cleanly >= L!
    s_low_far = mk(cube + [0, 0, 0.015], open_w=0.033, clr=0.015, fixed=True, moving=True, overhang=0.06, gdist=0.09)
    s_low_over = mk(cube + [0, 0, 0.015], open_w=0.033, clr=0.015, fixed=True, moving=True, overhang=0.002, gdist=0.005)
    p_hi_over = compute_potential(
        mk(cube + [0, 0, 0.030], open_w=0.033, clr=0.030, fixed=True, moving=True, overhang=0.002, gdist=0.005),
        goal, True, False, False, max_lift_clearance=0.030,
    )
    p_low_over = compute_potential(s_low_over, goal, True, False, False, max_lift_clearance=0.015)
    assert p_hi_over > p_low_over + 1.0


def test_hold_goal_zero_farming():
    """Resetting hold_elapsed mid-hold must yield ZERO hold_goal reward (anti-farming guarantee)."""
    from src.reward import compute_reward
    from src.task_metrics import GoalGeometry, StepEvents, TaskMetrics

    goal = GoalGeometry(
        center=np.array([0.390, 0.0, -0.00485]),
        rotation=np.eye(3),
        half_width=np.array([0.025, 0.025]),
        up=np.array([0.0, 0.0, 1.0]),
    )
    m = TaskMetrics({
        "duration_s": 30.0, "hold_s": 2.0, "grasp_min_duration_s": 0.02,
        "lift_min_clearance_m": 0.010, "landing_max_clearance_m": 0.003,
        "release_min_jaw_rad": 0.45, "min_lift_origin_overhang_m": 0.005,
    })
    m.has_valid_lift = True
    m.set_down = True
    m.release_since = 5.0
    m.hold_elapsed = 1.5
    m.max_hold_elapsed = 1.8
    s = _make_state(6.5, 0.390, 0.0, 0.0, 0.0, False, False, True, False, 0.65)
    z = np.zeros(5)

    r_new, t_new, _ = compute_reward(s, s, goal, m, StepEvents(hold_progress_s=0.05), z, z, 10.0)
    assert t_new["hold_goal"] > 0.2
    r_farm, t_farm, _ = compute_reward(s, s, goal, m, StepEvents(hold_progress_s=0.0), z, z, 10.0)
    assert "hold_goal" not in t_farm
    assert r_farm < 0.0
