"""12-12 저녁: 실행기 정책 루프의 관절 속도 제한을 실제 루프 주기로 계산하는 패치 (--loop-dt real 기본). 사용: patch_loop_dt.py <jetson_runner.py>"""
import sys
p = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else "hybrid"; s = open(p, encoding="utf-8").read()
if "LOOP_DT_MODE_DEFAULT" in s:
    print("already patched"); sys.exit(0)
a = "STOP_LONG_S = 3.0\n"
assert s.count(a) == 1, "anchor STOP_LONG_S"
s = s.replace(a, a + (
    "# 12-12 저녁: 실물 정책 루프는 약 16 Hz(60 ms)인데 관절 속도 제한을 고정 dt(50 ms)로 계산하면 관절이 설계 속도(control.yaml)의 83%로만 움직인다.\n"
    "# real이면 실제 루프 주기(50~75 ms로 자름)로 계산해 시뮬과 같은 rad/s로 움직인다. hybrid는 큐브 추정이 목표 중심에서 LOOP_DT_NEAR_GOAL_M 밖일 때만\n"
    "# real이고 목표 근처(놓기)는 이전과 같아 한 걸음당 움직임이 학습 때와 같다. fixed면 이전 실행기와 같다 (--loop-dt).\n"
    "LOOP_DT_MODE_DEFAULT = \"" + MODE + "\"\n"
    "LOOP_DT_MAX_S = 0.075\n"
    "LOOP_DT_NEAR_GOAL_M = 0.050\n"), 1)
a = "        success_shrink = max(0.0, float(getattr(args, \"success_shrink_mm\", SUCCESS_SHRINK_M * 1000.0))) * 1e-3\n        while not stop_flag and time.monotonic() < t_deadline:\n            t_loop = time.monotonic()\n"
assert s.count(a) == 1, "anchor policy loop"
s = s.replace(a, (
    "        success_shrink = max(0.0, float(getattr(args, \"success_shrink_mm\", SUCCESS_SHRINK_M * 1000.0))) * 1e-3\n"
    "        dt_mode = str(getattr(args, \"loop_dt\", LOOP_DT_MODE_DEFAULT))\n"
    "        real_dt = dt_mode in (\"real\", \"hybrid\")\n"
    "        t_loop_prev = None\n"
    "        print(f\"[CALIB] 관절 속도 제한 주기: {'실제 루프 주기 (' + format(dt * 1000, '.0f') + '~' + format(LOOP_DT_MAX_S * 1000, '.0f') + ' ms)' + (', 큐브가 목표 ' + format(LOOP_DT_NEAR_GOAL_M * 1000, '.0f') + ' mm 안이면 고정 ' + format(dt * 1000, '.0f') + ' ms' if dt_mode == 'hybrid' else '') if real_dt else '고정 ' + format(dt * 1000, '.0f') + ' ms'}\", flush=True)\n"
    "        while not stop_flag and time.monotonic() < t_deadline:\n"
    "            t_loop = time.monotonic()\n"
    "            step_dt = float(np.clip(t_loop - t_loop_prev, dt, LOOP_DT_MAX_S)) if (real_dt and t_loop_prev is not None) else dt\n"
    "            if dt_mode == \"hybrid\" and last_valid_xy is not None and float(np.linalg.norm(last_valid_xy - ctrl.goal_center[:2])) <= LOOP_DT_NEAR_GOAL_M:\n"
    "                step_dt = dt  # 목표 근처(놓기): 한 걸음당 관절 움직임을 학습 때와 같게\n"
    "            t_loop_prev = t_loop\n"), 1)
a = "            q_cmd, _ = ctrl.step(latest_q, latest_qd, last_valid_xy, dt=dt)\n"
assert s.count(a) == 1, "anchor ctrl.step"
s = s.replace(a, "            q_cmd, _ = ctrl.step(latest_q, latest_qd, last_valid_xy, dt=step_dt)\n", 1)
a = "    p.add_argument(\"--stop-mode\""
assert s.count(a) == 1, "anchor argparse"
s = s.replace(a, "    p.add_argument(\"--loop-dt\", choices=(\"real\", \"hybrid\", \"fixed\"), default=LOOP_DT_MODE_DEFAULT,\n"
                 "                   help=\"Joint speed limit period in the policy loop: real = measured loop period (50-75 ms), hybrid = real except within 50 mm of the goal, fixed = 1/hz (previous runner)\")\n" + a, 1)
open(p, "w", encoding="utf-8").write(s)
print("patched", p)
