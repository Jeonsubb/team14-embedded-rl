"""Advanced Pick-and-place 보상 함수.

simple (기본 방법): 거리만 줄이면 되는 단순 보상
    r = -|손끝-큐브| - |큐브-목표| + 성공 보너스 - 실패 벌점
    → '집어야 한다'는 정보가 없어서 큐브를 밀어서 옮기려는 동작에 빠지기 쉽다.

staged (개선 방법): Pick-and-place 단계를 따라가는 보상
    접근 → 잡기 → 들어 올리기 → 목표 위로 운반 → 내려놓고 해제
    각 단계 점수 중 가장 큰 값을 쓰므로(max) 다음 단계로 갈수록 보상이 커진다.

step 사전에 들어오는 값 (모두 base_link, m):
    eef, cube, goal_xy, grasped, lifted, cube_height, placed, inside, released,
    success, failure, action, previous_action
"""

from __future__ import annotations

import numpy as np


def _closeness(distance: float, scale: float = 10.0) -> float:
    """거리 0 → 1, 멀수록 → 0."""
    return float(1.0 - np.tanh(scale * distance))


def simple_reward(step: dict, cfg: dict) -> tuple[float, dict]:
    d_reach = float(np.linalg.norm(step["eef"] - step["cube"]))
    d_goal = float(np.linalg.norm(step["cube"][:2] - step["goal_xy"]))
    terms = {"reach": -d_reach, "goal": -d_goal}
    if step["success"]:
        terms["success"] = float(cfg["success_bonus"])
    if step["failure"]:
        terms["failure"] = -float(cfg["failure_penalty"])
    return float(sum(terms.values())), terms


def staged_reward(step: dict, cfg: dict) -> tuple[float, dict]:
    eef, cube, goal = step["eef"], step["cube"], step["goal_xy"]
    d_reach = float(np.linalg.norm(eef - cube))
    d_goal_xy = float(np.linalg.norm(cube[:2] - goal))

    r_reach = 0.25 * _closeness(d_reach)
    r_grasp = 0.35 if step["grasped"] else 0.0
    r_lift = 0.0
    r_carry = 0.0
    if step["grasped"] and step["lifted"]:
        r_lift = 0.35 + 0.15 * float(np.clip(step["cube_height"] / 0.03, 0.0, 1.0))
        r_carry = 0.5 + 0.3 * _closeness(d_goal_xy)
    r_place = 0.0
    if step["lifted"] and step["inside"]:
        r_place = 0.85 + (0.15 if step["released"] else 0.0)
        if step["placed"]:
            r_place = 1.2
    stage = max(r_reach, r_grasp, r_lift, r_carry, r_place)

    change = np.asarray(step["action"]) - np.asarray(step["previous_action"])
    terms = {
        "stage": stage,
        "smooth": -float(cfg["action_change_penalty"]) * float(np.dot(change, change)),
    }
    if step["success"]:
        terms["success"] = float(cfg["success_bonus"])
    if step["failure"]:
        terms["failure"] = -float(cfg["failure_penalty"])
    return float(sum(terms.values())), terms


def staged2_reward(step: dict, cfg: dict) -> tuple[float, dict]:
    """staged 의 문제를 고친 버전.

    문제: staged 는 '들고 있기만 해도' 매 step 0.5~0.8점을 준다. 성공하면 회차가 끝나서
    그 뒤의 점수를 못 받으므로, 할인율 0.98 기준으로 계산하면
        큐브를 목표 위에서 계속 들고 있기 ≈ 0.8 / 0.02            ≈ 40점
        내려놓고 2초 유지 후 성공       ≈ 1.2 × 27.7 + 20 × 0.45 ≈ 42점
    으로 거의 같다 → 굳이 놓을 이유가 없어 '들고 버티는' 행동에 머문다.
    해결: 단계 점수를 작게(stage_scale), 성공 보너스를 크게(success_bonus_staged2) 해서
          '끝까지 놓아서 성공'이 확실히 더 이득이 되게 한다.
              들고 버티기 ≈ 0.08 / 0.02 ≈ 4점,  놓고 성공 ≈ 3.3 + 50 × 0.45 ≈ 26점
    """
    reward, terms = staged_reward(step, cfg)
    scale = float(cfg.get("stage_scale", 0.1))
    terms["stage"] *= scale
    if step["success"]:
        terms["success"] = float(cfg.get("success_bonus_staged2", 50.0))
    return float(sum(terms.values())), terms


def advanced_potential(step: dict) -> float:
    """현재 상태에서 완료한 단계와 다음 단계까지의 거리를 점수화한다."""
    if step["placed"]:
        return 6.0 + 2.0 * step["hold_count"] / step["hold_steps"]

    if step["lowered"]:
        # 열기 명령부터 실제 해제까지 관절 속도 제한으로 여러 스텝이 걸린다.
        return 5.0 + 0.8 * step["opening"]

    if step["grasped"]:
        lift = float(np.clip(step["bottom_height"] / step["lift_margin"], 0.0, 1.0))
        if not step["lifted"]:
            return 1.0 + lift

        goal_distance = float(np.linalg.norm(step["cube"][:2] - step["goal_xy"]))
        carry = 1.0 - float(np.tanh(18.0 * goal_distance + 35.0 * step["goal_overflow"]))
        if step["carried"] and step["inside"]:
            # 바닥에 가까워지면서 큐브가 평평해질수록 점수를 높인다.
            surface_error = abs(step["bottom_height"]) + step["bottom_tilt"]
            return 3.0 + carry + _closeness(surface_error, 45.0)
        clearance = float(np.clip(step["bottom_height"] / 0.020, 0.0, 1.0))
        return 2.0 + 0.5 * clearance + carry

    distance = float(np.linalg.norm(step["eef"] - step["cube"]))
    near = _closeness(distance, 24.0)
    # 멀리서는 열린 채 접근하고, 집을 수 있는 위치에서 닫도록 유도한다.
    close_zone = float(np.clip(1.0 - distance / 0.025, 0.0, 1.0))
    return 0.65 * near + 0.35 * (step["opening"] * near * (1.0 - close_zone)
                                 + (1.0 - step["opening"]) * close_zone)


def advanced_milestone(step: dict) -> float:
    """회차 내 최초 도달한 단계와 최장 연속 유지에 줄 누적 점수."""
    if step["placed"]:
        return 10.0 + 2.0 * step["hold_count"] / step["hold_steps"]
    if step["lowered"]:
        return 7.0
    if step["carried"]:
        return 5.0
    if step["lifted"]:
        return 2.5
    return 0.75 if step["grasped"] else 0.0


def advanced_reward(step: dict, cfg: dict) -> tuple[float, dict]:
    """SAC 할인율을 적용한 단계 점수 변화와 성공·실패 보상을 계산한다."""
    change = np.asarray(step["action"][:3]) - np.asarray(step["previous_action"][:3])
    terminal = step["success"] or step["failure"]
    potential = 0.0 if terminal else step["potential"]
    terms = {
        "progress": step["gamma"] * potential - step["previous_potential"],
        "milestone": step["milestone_gain"],
        "push": -float(cfg.get("advanced_push_penalty", 0.15)) * step["push_fraction"],
        "smooth": -float(cfg["action_change_penalty"]) * float(np.dot(change, change)),
    }
    if step["success"]:
        terms["success"] = float(cfg.get("advanced_success_bonus", 40.0))
    if step["failure"]:
        terms["failure"] = -float(cfg["failure_penalty"])
    return float(sum(terms.values())), terms


REWARDS = {
    "simple": simple_reward,
    "staged": staged_reward,
    "staged2": staged2_reward,
    "advanced": advanced_reward,
}
