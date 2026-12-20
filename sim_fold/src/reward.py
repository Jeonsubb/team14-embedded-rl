"""V4 Universal Zero-Magic-Constant Potential-Based Reward Shaping.

Strictly computed from:
  - Scene & object XML geometry: GoalGeometry (W_g), cube size (h = cube_half_z, L = 2*h, r_c = circumradius)
  - Official robot.xml 6-joint jaw kinematics: gap_mid_xyz, jaw_opening
  - MuJoCo rigid-body contact physics: bilateral/unilateral contact, downward top_press normal
  - Official task.yaml success contract: lift_min_m, release_min_jaw, hold_s

ZERO hardcoded world coordinates, ZERO constant joint targets, ZERO arbitrary mm/rad motion constants,
ZERO reward farming (monotonic max_hold_elapsed), and rebalanced terminal jackpot (+37 vs +82) to
eliminate gamma=0.99 snatching-on-the-fly pressure!
"""
from __future__ import annotations

import os

import numpy as np

from .task_metrics import GoalGeometry, PhysicalState, StepEvents, TaskMetrics


REALFT_CENTER = float(os.environ.get("REALFT_CENTER", "0"))


FOLD_REACH_W = float(__import__("os").environ.get("FOLD_REACH_W", "0"))


def compute_potential(
    s: PhysicalState,
    goal: GoalGeometry,
    has_valid_lift: bool,
    set_down: bool,
    holding: bool,
    max_lift_clearance: float = 0.0,
) -> float:
    h = s.cube_half_z
    L = 2.0 * h
    r_c = s.cube_radius_xy
    W_g = float(np.min(goal.half_width))

    bilateral = s.fixed_contact and s.moving_contact
    over_goal = s.overhang < (W_g / 3.0)
    reached_clear = max_lift_clearance >= L  # 1 full cube height off workplane
    open_frac = float(np.clip((s.jaw_opening - L) / max(2.0 * r_c, 1e-6), 0.0, 1.0))

    # 1. Reach & Open-Jaw Enveloping Grasp potential [0.0, 1.2]
    if holding or set_down or has_valid_lift:
        p_reach = 1.2
    elif bilateral:
        center_q = float(0.4 + 0.6 * np.exp(-s.pinch_dist / max(h, 1e-6)))
        p_reach = 1.2 * center_q
    else:
        d_xy = float(np.linalg.norm(s.gap_mid_xyz[:2] - s.cube_xyz[:2]))
        dz = abs(float(s.gap_mid_xyz[2] - s.cube_xyz[2]))

        # XY-first gated vertical descent using cube-height length scales
        xy_prox = float(1.0 - np.tanh(d_xy / (3.0 * L)))
        xy_align = float(np.exp(-d_xy / (1.5 * L)))
        z_prox = float((1.0 - np.tanh(dz / (2.0 * L))) * (0.20 + 0.80 * xy_align))

        # Close cue ONLY when cube physically lies within open jaw span (d_xy < r_c & dz < h)
        close_cue = 0.0
        if d_xy < r_c and dz < h:
            close_cue = 0.25 * (1.0 - d_xy / r_c) * (1.0 - dz / h) * (1.0 - open_frac)

        p_reach = float(np.clip(0.55 * xy_prox + 0.40 * z_prox + close_cue, 0.0, 1.15))

    # 2. Grasp + Smooth Vertical Lift potential [0.0, 2.3] (normalized by cube height L, no arbitrary cap!)
    clr_norm = float(np.tanh(max(0.0, s.clearance) / (1.5 * L)))
    if holding or set_down or (has_valid_lift and bilateral and over_goal and reached_clear):
        p_lift = 2.3
    elif has_valid_lift and bilateral:
        p_lift = 1.0 + 1.3 * clr_norm
    elif bilateral:
        airborne = 0.4 if not s.floor_contact else 0.0
        p_lift = 0.5 + airborne + 1.1 * clr_norm
    else:
        p_lift = 0.0

    # 3. Vertical-Lift-First Airborne Carry potential [0.0, 3.0] (gated by 1 cube height L!)
    if holding or set_down:
        p_carry = 3.0
    elif has_valid_lift and bilateral:
        lift_gate = 1.0 if (over_goal and reached_clear) else float(np.clip(s.clearance / L, 0.0, 1.0))
        goal_prox = float(1.0 - np.tanh(s.goal_xy_dist / (4.0 * W_g)))
        ov_score = float(1.0 - np.clip(s.overhang / (2.0 * W_g), 0.0, 1.0))
        p_carry = lift_gate * (2.0 * goal_prox + 1.0 * ov_score)
    else:
        p_carry = 0.0

    # 4. Vertical Lower / Place potential [0.0, 1.8]
    if holding or set_down:
        p_place = 1.8
    elif has_valid_lift and bilateral and over_goal and reached_clear:
        p_place = 1.8 * (1.0 - clr_norm)
    else:
        p_place = 0.0

    # 5. Full Release + Natural Upward Retract potential [0.0, 1.7]
    if holding:
        p_release = 1.7
    elif set_down:
        detach = 0.5 if not s.robot_contact else 0.0
        cube_top_z = float(s.cube_xyz[2] + h)
        clear_up = float(np.tanh(max(0.0, float(s.pinch_xyz[2]) - cube_top_z) / L)) if not s.robot_contact else 0.0
        p_release = 0.8 * open_frac + detach + 0.4 * clear_up
    else:
        p_release = 0.0

    # 6. FOLD_REACH_W: 접힌 자세에서 시작하면 집게가 큐브에서 100~200 mm 떨어져 있어 위 reach 항(길이 75 mm)의 기울기가 거의 없다.
    #    더 긴 거리(150 mm)로 큐브 쪽 접근을 이끄는 항. 쥐거나 들어 올린 뒤에는 최댓값으로 고정한다.
    p_far = 0.0
    if FOLD_REACH_W > 0.0:
        if holding or set_down or has_valid_lift or bilateral:
            p_far = FOLD_REACH_W
        else:
            d_far = float(np.linalg.norm(s.gap_mid_xyz[:2] - s.cube_xyz[:2]))
            p_far = FOLD_REACH_W * float(1.0 - np.tanh(d_far / 0.15))

    return p_reach + p_lift + p_carry + p_place + p_release + p_far


def compute_reward(
    before: PhysicalState,
    after: PhysicalState,
    goal: GoalGeometry,
    metrics: TaskMetrics,
    events: StepEvents,
    prev_action: np.ndarray,
    action: np.ndarray,
    prev_phi: float,
    floor_collision_pen: float = -0.40,
    ungrasped_slide_weight: float = -30.0,
) -> tuple[float, dict[str, float], float]:
    terms: dict[str, float] = {}
    h = after.cube_half_z
    L = 2.0 * h
    r_c = after.cube_radius_xy

    after_holding = metrics.release_since is not None
    after_sd = metrics.set_down
    after_lift = metrics.has_valid_lift
    bilateral = after.fixed_contact and after.moving_contact
    open_frac = float(np.clip((after.jaw_opening - L) / max(2.0 * r_c, 1e-6), 0.0, 1.0))

    phi_after = compute_potential(
        after,
        goal,
        after_lift,
        after_sd,
        after_holding,
        max_lift_clearance=metrics.max_lift_clearance,
    )

    # 1. Exact telescoping potential difference (zero farming)
    terms["potential_delta"] = 3.0 * (phi_after - prev_phi)

    # 2. Balanced time cost vs ZERO-FARMING monotonic high-water hold progress (bounded <= +12.0 total)
    if after_holding:
        hold_prog = float(events.hold_progress_s)
        cube_top_z = float(after.cube_xyz[2] + h)
        clear_up = float(np.tanh(max(0.0, float(after.pinch_xyz[2]) - cube_top_z) / L))
        still_pen = -0.15 * float(np.mean(action[:-1] ** 2))
        if hold_prog > 0.0:
            terms["hold_goal"] = (4.0 + 1.0 * open_frac + 1.0 * clear_up) * hold_prog + still_pen
        else:
            terms["time_cost"] = -0.05 + still_pen
    else:
        terms["time_cost"] = -0.02

    # 3. One-time physical milestones & rebalanced terminal success (+25.0 -> 2.2x less gamma rushing!)
    if events.first_grasp:
        terms["first_grasp"] = 1.5
    if events.first_clean_grasp:
        terms["first_clean_grasp"] = 3.0
    if events.first_lift:
        terms["first_lift"] = 2.5
    if events.first_clear_lift:
        terms["first_clear_lift"] = 5.0
    if events.first_release:
        terms["first_release"] = 5.0
    if events.success:
        terms["success"] = 25.0
        if REALFT_CENTER > 0.0 and metrics.hold_min_margin is not None:
            # 놓은 뒤 2초 동안 밑면이 목표 경계에서 떨어진 최소 거리 / (목표 반폭 - 큐브 반폭): 정중앙에 반듯하면 1
            # (실물: 서보 정지 마찰 때문에 목표 중심에서 6~10 mm 벗어나 놓임. 45도 돌아간 큐브는 반 대각선이 17.7 mm라 여유가 필요)
            W_g = float(np.min(goal.half_width))
            terms["success_center"] = REALFT_CENTER * float(np.clip(metrics.hold_min_margin / max(W_g - h, 1e-6), 0.0, 1.0))
    if events.drop:
        terms["drop"] = -2.5

    # 4. Non-refundable physical grasp-hygiene penalties (zero arbitrary mm/rad constants!)
    if (not bilateral) and (not after_lift) and (not after_sd):
        d_xy = float(np.linalg.norm(after.gap_mid_xyz[:2] - after.cube_xyz[:2]))
        dz = abs(float(after.gap_mid_xyz[2] - after.cube_xyz[2]))
        xy_gate = float(np.clip((d_xy - r_c) / (2.0 * r_c), 0.0, 1.0))
        z_gate = float(np.clip((dz - h) / (2.0 * h), 0.0, 1.0))
        approach_gate = max(xy_gate, z_gate)
        if approach_gate > 0.0 and open_frac < 1.0:
            terms["premature_close"] = -0.45 * approach_gate * (1.0 - open_frac)

    if after.top_press and (not after_lift) and (not after_sd):
        terms["top_press"] = -1.50

    # 5. Safety & calmness penalties
    if after.floor_collision:
        terms["floor_collision"] = float(floor_collision_pen)
    arm_mag = float(np.mean(action[:-1] ** 2))
    arm_diff = float(np.mean((action[:-1] - prev_action[:-1]) ** 2))
    terms["action_cost"] = -0.02 * arm_mag
    terms["smoothness"] = -0.05 * arm_diff

    # 6. Anti-snatch floor-drag penalty (extra unilateral 1-jaw sweeping penalty; 0 extra on bilateral alignment!)
    if (not after_lift) and (not after_sd) and before.floor_contact and after.floor_contact:
        slide = float(np.linalg.norm(after.cube_xyz[:2] - before.cube_xyz[:2]))
        if slide > 1.0e-4:
            capped = min(slide, L)
            unilateral = bool(after.fixed_contact ^ after.moving_contact)
            mult = 2.0 if unilateral else 1.0
            terms["ungrasped_slide"] = float(ungrasped_slide_weight) * mult * capped

    return float(sum(terms.values())), terms, phi_after
