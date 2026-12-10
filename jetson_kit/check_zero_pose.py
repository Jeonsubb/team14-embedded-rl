#!/usr/bin/env python3
"""Step 2: Torque-OFF Servo Zero-Offset & Direction Check (/real/joint_states + live FK)."""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import yaml

from kinematics import ArmKinematics

KIT = Path(__file__).resolve().parent


def main() -> None:
    import rclpy
    from sensor_msgs.msg import JointState

    ctrl = yaml.safe_load((KIT / "config/control.yaml").read_text(encoding="utf-8"))
    names = list(ctrl["joint_names"])
    q_low = np.array(ctrl["joint_low_rad"], dtype=np.float64)
    q_high = np.array(ctrl["joint_high_rad"], dtype=np.float64)
    ready_q = np.array(ctrl["ready_rad"], dtype=np.float64)
    # Real encoder reading = simulation angle + real_minus_sim_rad (Lab 410: gripper +0.15 rad)
    real_minus_sim = np.array(ctrl.get("real_minus_sim_rad", [0.0] * 6), dtype=np.float64)
    kin = ArmKinematics(q_low, q_high)

    rclpy.init()
    node = rclpy.create_node("check_zero_pose")
    latest_q: np.ndarray | None = None

    def _on_js(msg: JointState):
        nonlocal latest_q
        idx = {n: i for i, n in enumerate(msg.name)}
        if all(n in idx for n in names):
            latest_q = np.array([msg.position[idx[n]] for n in names], dtype=np.float64) - real_minus_sim

    node.create_subscription(JointState, "/real/joint_states", _on_js, 10)
    print("Waiting for /real/joint_states (터미널 1에서 arm_io_node.py가 실행 중이어야 합니다) ...")
    print("Ctrl+C로 종료합니다.\n")

    try:
        last_print = 0.0
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            now = time.monotonic()
            if latest_q is not None and now - last_print >= 0.4:
                last_print = now
                pinch, app, _, _ = kin.fk(latest_q[:5])
                _, _, gap_mid, open_w = kin.jaw_pads(latest_q)
                pitch_deg = float(np.rad2deg(np.arcsin(np.clip(-app[2], -1.0, 1.0))))
                print("\033[H\033[J", end="")
                print("=== Lab 410 실시간 관절 상태 점검 (토크 OFF 상태에서 손으로 움직여 확인) ===")
                print(f"(Meas = 실물 읽음값 - real_minus_sim_rad {np.round(real_minus_sim, 3).tolist()} : 시뮬 기준 각도)")
                print(f"{'Joint':15s} {'Meas(rad)':>10s} {'Meas(deg)':>10s} {'Safe Range(rad)':>18s} {'Ready(rad)':>11s} {'Status'}")
                for i, n in enumerate(names):
                    val = latest_q[i]
                    ok = q_low[i] <= val <= q_high[i]
                    st = "OK" if ok else "OUT-OF-V4-RANGE!"
                    print(f"{n:15s} {val:+10.3f} {np.rad2deg(val):+10.1f} [{q_low[i]:+6.2f}, {q_high[i]:+6.2f}] {ready_q[i]:+11.3f}   {st}")
                print("-" * 78)
                print(
                    f"FK pinch_xyz = ({pinch[0]*1000:5.1f}, {pinch[1]*1000:+5.1f}, {pinch[2]*1000:5.1f}) mm | "
                    f"gap_mid = ({gap_mid[0]*1000:5.1f}, {gap_mid[1]*1000:+5.1f}, {gap_mid[2]*1000:5.1f}) mm"
                )
                print(f"Pitch = {pitch_deg:4.1f} deg | Jaw opening = {open_w*1000:4.1f} mm")
                print("\n확인 포인트:")
                print("  1. 큐브를 물렸을 때 gripper 값이 ~0.15(시뮬 기준, 실물 읽음값 ~0.30), 열면 ~0.65인지 확인")
                print("  2. 두 턱을 작업판과 수평으로 두었을 때 wrist_roll이 약 +1.62 rad(+93 deg)인지 확인")
                print("     wrist_roll이 음수이면 손목 카메라 선이 감긴 방향입니다. 절대 그 상태로 토크를 켜지 마세요.")
                print("  3. 축 영점이 크게 어긋나면 config/joints.yaml의 zero_offset_rad를 조정하세요.")
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        print("\nStopped cleanly.")


if __name__ == "__main__":
    main()
