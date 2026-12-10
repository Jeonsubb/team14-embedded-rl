"""Strict contact, airborne-carry, footprint, full-release, and 2s hold evaluator (V4 universal geometry).

Completely decoupled from policy control (used only for metrics, termination, and reward).
All physical events derive strictly from scene/object XML geometry and official task.yaml contract.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CUBE_SIGNS = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)


@dataclass(frozen=True)
class GoalGeometry:
    center: np.ndarray      # (3,) base_link meters (on workplane)
    rotation: np.ndarray    # (3, 3)
    half_width: np.ndarray  # (2,) half X, half Y (from XML goal_area site)
    up: np.ndarray          # (3,) workplane normal (0, 0, 1)

    def footprint_margin(self, footprint_world: np.ndarray) -> float:
        local = (footprint_world - self.center) @ self.rotation
        return float(np.min(self.half_width - np.abs(local[:, :2])))

    def overhang(self, footprint_world: np.ndarray) -> float:
        return max(0.0, -self.footprint_margin(footprint_world))


def cube_corners_and_footprint(
    pos: np.ndarray, rot: np.ndarray, half_size: np.ndarray, up: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    corners = (CUBE_SIGNS * half_size) @ rot.T + pos
    alignment = up @ rot
    axis = int(np.argmax(np.abs(alignment)))
    down_sign = -1 if alignment[axis] >= 0.0 else 1
    footprint = corners[CUBE_SIGNS[:, axis] == down_sign]
    return corners, footprint


@dataclass(frozen=True)
class PhysicalState:
    time: float
    cube_xyz: np.ndarray
    cube_half_z: float       # from XML model.geom_size[cube_gid, 2]
    cube_radius_xy: float    # circumradius norm(cube_half[:2]) from XML
    pinch_xyz: np.ndarray
    pinch_dist: float
    gap_mid_xyz: np.ndarray  # exact 6-joint robot.xml midpoint 0.5*(p_fixed + p_moving)
    gap_dist: float          # distance from gap_mid_xyz to cube center
    jaw_opening: float       # exact physical distance norm(p_moving - p_fixed) in meters
    clearance: float         # lowest corner Z above workplane (m)
    overhang: float          # bottom-face overhang outside goal square (m)
    margin: float            # signed inward margin (m)
    goal_xy_dist: float      # cube center XY distance to goal center (m)
    fixed_contact: bool
    moving_contact: bool
    floor_contact: bool
    robot_contact: bool      # any robot geom touching cube
    top_press: bool          # downward contact normal on cube top face (MuJoCo physics)
    floor_collision: bool    # any robot geom colliding with floor
    jaw_angle: float


@dataclass(frozen=True)
class StepEvents:
    first_grasp: bool = False
    first_clean_grasp: bool = False
    first_lift: bool = False
    first_clear_lift: bool = False
    first_release: bool = False
    drop: bool = False
    success: bool = False
    hold_progress_s: float = 0.0


class TaskMetrics:
    """Tracks official Advanced pick-and-place criteria + pre-lift floor drag telemetry."""

    STAGES = ("ready", "grasp", "lift", "carry", "set_down", "release", "success")

    def __init__(self, task_cfg: dict):
        self.duration_s = float(task_cfg["duration_s"])
        self.hold_s = float(task_cfg["hold_s"])
        self.grasp_min_s = float(task_cfg["grasp_min_duration_s"])
        self.lift_min_m = float(task_cfg["lift_min_clearance_m"])
        self.landing_max_m = float(task_cfg["landing_max_clearance_m"])
        self.release_min_jaw = float(task_cfg["release_min_jaw_rad"])
        self.min_lift_origin_overhang = float(task_cfg["min_lift_origin_overhang_m"])
        self.reset()

    def reset(self, initial_cube_xy: np.ndarray | None = None) -> None:
        self.initial_cube_xy: np.ndarray | None = None if initial_cube_xy is None else np.asarray(initial_cube_xy, dtype=np.float64).copy()
        self.prev_cube_xy: np.ndarray | None = None if initial_cube_xy is None else self.initial_cube_xy.copy()
        self.prev_floor_contact: bool = True
        self.floor_drag_dist: float = 0.0
        self.first_lift_disp: float | None = None
        self.had_any_valid_lift: bool = False

        self.grasp_since: float | None = None
        self.has_valid_lift: bool = False
        self.lift_origin_xy: np.ndarray | None = None
        self.lift_origin_overhang: float = 0.0
        self.max_carry_dist: float = 0.0
        self.max_lift_clearance: float = 0.0
        self.last_clearance: float = 0.0
        self.set_down: bool = False
        self.release_since: float | None = None
        self.hold_elapsed: float = 0.0
        self.max_hold_elapsed: float = 0.0
        self.hold_min_margin: float | None = None
        self.best_stage_idx: int = 0
        self.rewarded: set[str] = set()

    @property
    def stage(self) -> str:
        return self.STAGES[self.best_stage_idx]

    @property
    def is_carrying(self) -> bool:
        return self.has_valid_lift and self.grasp_since is not None and not self.set_down

    def update(self, s: PhysicalState) -> StepEvents:
        t = min(s.time, self.duration_s)
        bilateral = s.fixed_contact and s.moving_contact
        in_goal = s.overhang <= 1.0e-7
        cube_h = 2.0 * s.cube_half_z

        if self.initial_cube_xy is None:
            self.initial_cube_xy = s.cube_xyz[:2].copy()
        if self.prev_cube_xy is not None:
            if (not self.has_valid_lift) and (not self.set_down) and self.prev_floor_contact and s.floor_contact:
                step_slide = float(np.linalg.norm(s.cube_xyz[:2] - self.prev_cube_xy))
                if step_slide > 1.0e-5:
                    self.floor_drag_dist += step_slide
        self.prev_cube_xy = s.cube_xyz[:2].copy()
        self.prev_floor_contact = s.floor_contact

        if bilateral:
            if self.grasp_since is None:
                self.grasp_since = t
        else:
            self.grasp_since = None

        stable_grasp = self.grasp_since is not None and (t - self.grasp_since) >= self.grasp_min_s
        lifted_now = stable_grasp and (not s.floor_contact) and (s.clearance >= self.lift_min_m)

        dropped = False
        if lifted_now:
            if not self.has_valid_lift:
                # Official anti-cheating: cube must be lifted >= lift_min_m from OUTSIDE goal square
                if s.overhang >= self.min_lift_origin_overhang:
                    self.has_valid_lift = True
                    if not self.had_any_valid_lift:
                        self.had_any_valid_lift = True
                        self.first_lift_disp = float(np.linalg.norm(s.cube_xyz[:2] - self.initial_cube_xy))
                    self.lift_origin_xy = s.cube_xyz[:2].copy()
                    self.lift_origin_overhang = s.overhang
                    self.max_lift_clearance = max(self.max_lift_clearance, s.clearance)
                    self.set_down = False
                    self.release_since = None
            else:
                self.max_carry_dist = max(
                    self.max_carry_dist,
                    float(np.linalg.norm(s.cube_xyz[:2] - self.lift_origin_xy)),
                )
                self.max_lift_clearance = max(self.max_lift_clearance, s.clearance)
                self.set_down = False
                self.release_since = None
        elif self.has_valid_lift and self.set_down and ((not in_goal) or (s.clearance >= self.lift_min_m)):
            # Only invalidate set_down if cube actually left goal square or bounced/lifted >= lift_min_m off floor
            self.has_valid_lift = False
            self.max_lift_clearance = 0.0
            self.set_down = False
            self.release_since = None
            dropped = True
        elif self.has_valid_lift and in_goal and (
            (s.floor_contact and (s.robot_contact or self.last_clearance <= s.cube_half_z))
            or (bilateral and s.clearance <= self.landing_max_m)
        ):
            self.set_down = True
        elif self.has_valid_lift and (not self.set_down) and (s.floor_contact or (not (s.fixed_contact or s.moving_contact))):
            self.has_valid_lift = False
            self.max_lift_clearance = 0.0
            dropped = True
        self.last_clearance = s.clearance

        if stable_grasp:
            self.best_stage_idx = max(self.best_stage_idx, 1)
        if self.has_valid_lift:
            self.best_stage_idx = max(self.best_stage_idx, 2)
            if self.max_carry_dist >= cube_h:
                self.best_stage_idx = max(self.best_stage_idx, 3)
        if self.set_down:
            self.best_stage_idx = max(self.best_stage_idx, 4)

        holding = (
            self.set_down
            and s.floor_contact
            and in_goal
            and (s.jaw_angle >= self.release_min_jaw)
            and (not s.robot_contact)
        )
        released_now = False
        if holding:
            if self.release_since is None:
                self.release_since = t
                self.hold_min_margin = s.margin
                released_now = True
            else:
                self.hold_min_margin = min(self.hold_min_margin, s.margin)
            self.hold_elapsed = max(0.0, t - self.release_since)
            self.best_stage_idx = max(self.best_stage_idx, 5)
        else:
            self.release_since = None
            self.hold_elapsed = 0.0

        hold_prog = max(0.0, self.hold_elapsed - self.max_hold_elapsed)
        if hold_prog > 0.0:
            self.max_hold_elapsed = self.hold_elapsed

        success = (
            holding
            and (s.time <= self.duration_s + 1.0e-9)
            and (self.hold_elapsed >= self.hold_s - 1.0e-9)
        )
        if success:
            self.best_stage_idx = 6

        # Pure physical events derived strictly from cube geometry (h = cube_half_z, L = 2*h)
        clean_grasp = bool(
            stable_grasp
            and (not s.top_press)
            and (abs(float(s.gap_mid_xyz[2] - s.cube_xyz[2])) <= s.cube_half_z)
        )
        clear_lift = bool(self.has_valid_lift and bilateral and (s.clearance >= cube_h))
        flags = {}
        for name, cond in (
            ("grasp", stable_grasp),
            ("clean_grasp", clean_grasp),
            ("lift", self.has_valid_lift),
            ("clear_lift", clear_lift),
            ("release", released_now),
        ):
            first = bool(cond and name not in self.rewarded)
            if first:
                self.rewarded.add(name)
            flags[f"first_{name}"] = first

        return StepEvents(
            first_grasp=flags["first_grasp"],
            first_clean_grasp=flags["first_clean_grasp"],
            first_lift=flags["first_lift"],
            first_clear_lift=flags["first_clear_lift"],
            first_release=flags["first_release"],
            drop=dropped,
            success=success,
            hold_progress_s=hold_prog,
        )
