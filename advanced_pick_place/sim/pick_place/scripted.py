"""스크립트(정답) 동작 — RL이 아니다.

용도
  1) 환경 검증: "이 시뮬레이션에서 Pick-and-place가 물리적으로 가능한가?"를 먼저 확인
  2) 시범 데이터: --demo-episodes 로 SAC Replay Buffer를 미리 채우는 개선 방법

제출용 영상·실물 시험에는 반드시 RL 정책(policy_*.zip)을 사용한다.

실행 예) python -m pick_place.scripted --episodes 10
"""

from __future__ import annotations

import argparse

import numpy as np

from .env import PickPlaceEnv
from .geometry import bottom_corners, corners_inside_square


class ScriptedPolicy:
    PHASES = ("above_cube", "descend", "close", "lift", "above_goal", "lower", "open", "retreat")

    def __init__(self, env: PickPlaceEnv, quiet: bool = False) -> None:
        self.quiet = quiet
        self.drops = []               # 놓친 단계 기록 (자동 시험용)
        self.env = env
        c = env.cfg["scripted"]
        self.approach_h = float(c["approach_height_m"])
        self.grasp_off = float(c["grasp_z_offset_m"])
        self.carry_h = float(c["carry_height_m"])
        self.place_off = float(c["place_z_offset_m"])
        self.place_bias = np.asarray(c.get("place_bias_xy_m", [0.0, 0.0]), dtype=np.float64)
        self.place_xy_tol = float(c.get("place_xy_tolerance_m", 0.003))
        self.replace_outside = bool(c.get("replace_if_outside", True))
        self.replaces = 0             # 칸 밖이라 다시 놓은 횟수
        self.close_wait = int(c["close_wait_steps"])
        self.open_wait = int(c["open_wait_steps"])
        self.tol = float(c["position_tolerance_m"])
        self.scale = np.asarray(env.task["control"]["action_scale_m"])
        self.reset()

    def reset(self) -> None:
        self.phase = 0
        self.timer = 0
        self.phase_steps = 0          # 현재 phase에 머문 step 수
        self.eef_history = []         # 최근 손끝 위치 (멈춤 감지용)
        self.stalled = False

    def _is_stalled(self, eef) -> bool:
        """손끝이 10 step 동안 0.5 mm도 안 움직이면 '막혔다'고 본다.
        예) 그리퍼 끝이 바닥·큐브에 닿아 목표 높이까지 못 내려가는 경우."""
        self.eef_history.append(np.asarray(eef).copy())
        self.eef_history = self.eef_history[-10:]
        if self.phase_steps < 15 or len(self.eef_history) < 10:
            return False
        return bool(np.linalg.norm(self.eef_history[-1] - self.eef_history[0]) < 0.0005)

    def _move(self, eef, target, grip: float, tol=None) -> tuple[np.ndarray, bool]:
        delta = np.asarray(target) - eef
        a = np.clip(delta / self.scale, -1.0, 1.0)
        reached = bool(np.linalg.norm(delta) < (tol or self.tol))
        return np.append(a, grip), reached

    def _goal_target_xy(self, eef, cx, cy) -> tuple[float, float]:
        """큐브 중심을 목표 중심에 놓기 위한 손끝 xy = 목표 + (손끝 - 큐브).
        큐브가 손 안에 있을 때만 보정하고, 보정량은 최대 2 cm (놓쳤을 때 폭주 방지)."""
        gx, gy = self.env.goal_xy + self.place_bias
        offset = np.array([eef[0] - cx, eef[1] - cy])
        if np.linalg.norm(offset) > 0.03:          # 큐브가 손에서 3 cm 넘게 떨어짐 = 놓친 상태
            return gx, gy
        offset = np.clip(offset, -0.02, 0.02)
        return gx + offset[0], gy + offset[1]

    def _cube_lost(self, eef) -> bool:
        """들고 가는 중 큐브를 놓쳤는가 (큐브가 손에서 3 cm 넘게 떨어짐)."""
        return bool(np.linalg.norm(self.env.cube_position() - eef) > 0.03)

    def act(self) -> np.ndarray:
        env = self.env
        eef = env.eef_position()
        cx, cy, _ = env.observed_cube()
        rest_z = env.surface_z + env.half              # 바닥에 놓인 큐브 중심 높이
        gx, gy = env.goal_xy
        name = self.PHASES[min(self.phase, len(self.PHASES) - 1)]
        OPEN, CLOSE = -1.0, 1.0
        self.phase_steps += 1
        stalled = self._is_stalled(eef)

        if name == "above_cube":
            a, ok = self._move(eef, [cx, cy, rest_z + self.approach_h], OPEN, tol=0.006)
            if ok:
                self.timer += 1
                ok = self.timer > 10                  # 손목 roll 정렬 시간
        elif name == "descend":
            a, ok = self._move(eef, [cx, cy, rest_z + self.grasp_off], OPEN)
            ok = ok or stalled                        # 더 못 내려가면 그 높이에서 잡는다
        elif name == "close":
            a, _ = self._move(eef, [cx, cy, rest_z + self.grasp_off], CLOSE)
            a[:3] = 0.0
            self.timer += 1
            ok = self.timer > self.close_wait
        elif name == "lift":
            a, ok = self._move(eef, [eef[0], eef[1], rest_z + self.grasp_off + self.carry_h], CLOSE)
            a[:3] = np.clip(a[:3], -0.6, 0.6)         # 들 때는 천천히 (미끄러짐 방지)
        elif name == "above_goal":
            # 잡는 점이 아니라 '큐브 중심'을 목표 중심 위로 보낸다.
            # 큐브는 그리퍼 안에서 몇 mm 어긋나게 물리므로, 손끝-큐브 차이만큼 보정한다.
            tx, ty = self._goal_target_xy(eef, cx, cy)
            a, ok = self._move(eef, [tx, ty, rest_z + self.grasp_off + self.carry_h], CLOSE)
            a[:3] = np.clip(a[:3], -0.6, 0.6)         # 운반도 천천히 (최대 약 5 mm/step)
            if ok:
                self.timer += 1
                ok = self.timer > 10                  # 운반 중 yaw 정렬 시간
        elif name == "lower":
            tx, ty = self._goal_target_xy(eef, cx, cy)
            corners = bottom_corners(env.cube_position(), env.cube_rotation(), env.half)
            bottom_gap = float(np.min(corners[:, 2])) - env.surface_z
            # 손에 기울어 물린 큐브도 밑면 기준으로 작업면까지 내린다.
            target_gap = min(self.place_off, 0.5 * env.checker.surface_tol)
            tz = eef[2] + target_gap - bottom_gap
            a, ok = self._move(eef, [tx, ty, tz], CLOSE)
            a[:3] = np.clip(a[:3], -0.5, 0.5)         # 내려놓을 때는 천천히 (최대 4 mm/step)
            aim = self.env.goal_xy + self.place_bias
            xy_err = float(np.hypot(cx - aim[0], cy - aim[1]))
            aligned = xy_err < self.place_xy_tol or self.phase_steps > 60
            lowered = env.checker.state.lowered
            if lowered and aligned:
                a[:3] = 0.0
                self.timer += 1
            else:
                self.timer = 0
            ok = self.timer >= 3
            if stalled and not lowered and self.phase_steps % 20 == 0:
                if not self.quiet:
                    st = env.checker.state
                    print(f"  [내려놓기 대기] 밑면 높이 {bottom_gap * 1000:+.1f} mm | "
                          f"운반 {st.carried} | 목표 안 {st.inside} | 작업면 접촉 범위 {st.on_surface} | 잡기 {st.grasped}")
        elif name == "open":
            a = np.array([0.0, 0.0, 0.0, OPEN])       # 팔은 멈춘 채 그리퍼만 연다
            self.timer += 1
            opened = env.q6()[5] >= env.task["success"]["release_gripper_rad"] + 0.05
            # 그리퍼가 실제로 충분히 열린 뒤 몇 step 더 기다린다 (최대 3초)
            ok = (opened and self.timer > self.open_wait) or self.timer > 60
        else:  # retreat: 그리퍼를 연 채 '천천히 수직으로' 위로 빠진다
            a, ok = self._move(eef, [eef[0], eef[1], rest_z + 0.06], OPEN)
            a[:3] = np.clip(a[:3], -0.4, 0.4)         # 빠르게 빠지면 턱이 큐브를 건드린다
            ok = False
            self.timer += 1
            # 다 빠진 뒤 큐브가 칸 밖으로 삐져나와 있고 시간이 남았으면 → 다시 집어서 다시 놓기
            if self.replace_outside and self.timer == 25 and env.data.time < 20.0:
                corners = bottom_corners(env.cube_position(), env.cube_rotation(), env.half)
                half = float(env.task["goal"]["half_size_m"])
                if not corners_inside_square(corners, env.goal_xy, half):
                    self.replaces += 1
                    if not self.quiet:
                        print(f"  [다시 놓기] 큐브가 칸 밖으로 삐져나옴 → 다시 집어서 놓음 ({self.replaces}회째)")
                    self.phase, self.timer, self.phase_steps, self.eef_history = 0, 0, 0, []

        # 들거나 운반하는 중에 큐브를 놓치면 처음(큐브 위로 이동)부터 다시
        if name in ("lift", "above_goal", "lower") and self.phase_steps > 5 and self._cube_lost(eef):
            self.drops.append(name)
            if not self.quiet:
                print(f"  [재시도] {name} 단계에서 큐브를 놓침 → 다시 잡으러 감")
            self.phase, self.timer, self.phase_steps, self.eef_history = 0, 0, 0, []
            return np.array([0.0, 0.0, 0.3, -1.0], dtype=np.float32)
        if name in ("above_cube", "lift", "above_goal") and self.phase_steps > 150:
            ok = True                                 # 7.5초 넘게 못 가면 다음 단계로 (멈춤 방지)
        if ok and name != "retreat":
            self.stalled = stalled
            self.phase += 1
            self.timer = 0
            self.phase_steps = 0
            self.eef_history = []
        return a.astype(np.float32)

    @property
    def phase_name(self) -> str:
        return self.PHASES[min(self.phase, len(self.PHASES) - 1)]


def run_episode(env: PickPlaceEnv, seed: int, collect=None, debug_every: int = 0) -> dict:
    policy = ScriptedPolicy(env)
    obs, info = env.reset(seed=seed)
    total = 0.0
    step = 0
    while True:
        action = policy.act()
        q_before = env.q6()
        next_obs, reward, terminated, truncated, info = env.step(action)
        step += 1
        if debug_every and (step <= 5 or step % debug_every == 0):
            eef = env.eef_position()
            ctrl = env.data.ctrl[env.actuator_ids]
            print(f"  step {step:3d} phase {policy.phase_name:10s} action {np.round(action, 2)} "
                  f"eef {np.round(eef, 3)} cube {np.round(info['cube_position'], 3)}\n"
                  f"           IK오차 {info['ik_error']*1000:6.1f}mm 거부 {info['ik_rejected']} "
                  f"| 관절 변화 {np.round(env.q6() - q_before, 3)} | 명령-측정 {np.round(ctrl - env.q6(), 3)}\n"
                  f"           그리퍼 각도 {env.q6()[5]:.3f}rad (명령 {ctrl[5]:.3f}) | 두 턱 접촉(잡음) {info['grasped']} "
                  f"| 손끝z-큐브z {(eef[2] - info['cube_position'][2])*1000:+.1f}mm "
                  f"| 턱 yaw {np.degrees(env.kin.jaw_yaw()):+.0f}° 큐브 yaw {np.degrees(env.cube_yaw()):+.0f}°\n"
                  f"           운반 {env.checker.state.carried} | 내려놓음 {env.checker.state.lowered} "
                  f"| 해제 {env.checker.state.released} | 유지 {info['hold_count']}/{env.checker.hold_steps}")
        if collect is not None:
            collect(obs, next_obs, action, reward, terminated, truncated, info)
        total += reward
        obs = next_obs
        if terminated or truncated:
            break
    final = info["cube_position"]
    return {"final_dx_mm": (final[0] - env.goal_xy[0]) * 1000, "final_dy_mm": (final[1] - env.goal_xy[1]) * 1000,
            "final_yaw_deg": float(np.degrees(env.cube_yaw())),
            "seed": seed, "success": info["is_success"], "stage": info["stage"],
            "phase": policy.phase_name, "reason": info["failure_reason"],
            "time_s": info["sim_time_s"], "return": total}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--debug", type=int, default=0, metavar="N",
                        help="N step마다 IK·관절 상태 출력 (예: --debug 20)")
    args = parser.parse_args()
    from . import __version__
    print(f"[pick_place 코드 버전 {__version__}]")
    env = PickPlaceEnv()
    results = []
    for seed in range(args.start_seed, args.start_seed + args.episodes):
        r = run_episode(env, seed, debug_every=args.debug)
        results.append(r)
        print(f"seed {seed:3d} | {'성공' if r['success'] else '실패'} | 단계 {r['stage']} "
              f"| 마지막 phase {r['phase']:10s} | {r['time_s']:5.1f}s | {r['reason']}\n"
              f"          최종 큐브 위치 - 목표 중심: dx {r['final_dx_mm']:+6.1f} mm, dy {r['final_dy_mm']:+6.1f} mm, "
              f"yaw {r['final_yaw_deg']:+5.1f}°  (yaw 0이면 허용 ±12.5 mm)")
    rate = np.mean([r["success"] for r in results])
    # 큐브가 목표 근처(2 cm 안)에 놓인 회차의 평균 어긋남 → 늘 한쪽으로 밀리면 그만큼 반대로 조준
    near = [r for r in results if abs(r["final_dx_mm"]) < 20 and abs(r["final_dy_mm"]) < 20]
    if near:
        mdx = float(np.mean([r["final_dx_mm"] for r in near]))
        mdy = float(np.mean([r["final_dy_mm"] for r in near]))
        bias = np.array(env.cfg["scripted"].get("place_bias_xy_m", [0.0, 0.0])) * 1000
        print(f"\n놓은 위치 평균 어긋남: dx {mdx:+.1f} mm, dy {mdy:+.1f} mm  ({len(near)}회 기준)")
        if abs(mdx) > 2 or abs(mdy) > 2:
            nb = (bias - [mdx, mdy]) / 1000
            print(f"  → 늘 한쪽으로 밀립니다. config.yaml 의 scripted.place_bias_xy_m 를 "
                  f"[{nb[0]:.4f}, {nb[1]:.4f}] 로 바꿔 보세요")
    print(f"\n스크립트 성공률: {rate:.0%}  (대부분 성공해야 RL 학습으로 넘어간다)")
    env.close()


if __name__ == "__main__":
    main()
