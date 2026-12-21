"""12-12: jetson_runner.py에 멈춤 판정 변형(--stop-mode 2)을 넣는다. 사용: python -I patch_stop_mode.py <jetson_runner.py>
 2: 큐브 중심 추정이 목표 중앙 (반폭 - STOP_FAST_MM) 안이면 지금처럼 1초 뒤 멈춤. 그 밖이면(밑면이 확실히 걸침) 정책을 이어 가다가,
    EE가 STOP_RET_Z_M 위로 물러났거나 턱이 STOP_LONG_S 동안 열려 있으면 멈춤."""
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
a = "SUCCESS_SHRINK_M = 0.0\n"
b = a + """# 12-12 (v16): 멈춤 판정 변형. 큐브 중심이 목표 중앙 16 mm(= 반폭 25 - 9) 밖이면 큐브가 목표 축과 나란해도 밑면이 걸치므로,
# 바로 멈추지 않고 정책이 다시 쥐어 고칠 기회를 준다. 정책이 놓고 위로 물러나면(EE z > 60 mm) 또는 턱이 3초 열려 있으면 멈춘다.
# 시뮬 격자(v15 가중치) 1046 -> 1056/1120 (밑면 넘침 52 -> 31). --stop-mode 1이면 이전과 같다.
STOP_MODE_DEFAULT = 2
STOP_FAST_M = 0.009
STOP_RET_Z_M = 0.060
STOP_LONG_S = 3.0
"""
assert s.count(a) == 1; s = s.replace(a, b)
a = """            if not args.no_success_stop and release_steps >= int(SUCCESS_HOLD_S * ctrl.hz):"""
b = """            stop_ok = release_steps >= int(SUCCESS_HOLD_S * ctrl.hz)
            if stop_ok and int(getattr(args, "stop_mode", STOP_MODE_DEFAULT)) == 2:
                fast = bool(np.all(np.abs(d_goal) <= ctrl.goal_half_width - STOP_FAST_M))
                ee_z_now = float(ctrl.kin.fk(latest_q[:5])[0][2])
                stop_ok = fast or ee_z_now > STOP_RET_Z_M or release_steps >= int(STOP_LONG_S * ctrl.hz)
            if not args.no_success_stop and stop_ok:"""
assert s.count(a) == 1; s = s.replace(a, b)
a = """    p.add_argument("--no-return-home", action="store_true","""
b = """    p.add_argument("--stop-mode", type=int, default=STOP_MODE_DEFAULT, choices=(1, 2),
                   help="성공 정지 판정: 1 = 중심이 목표 안 + 턱 1초 열림, 2 = 중심이 목표 중앙 16 mm 밖이면 정책이 물러나거나 3초 열릴 때까지 이어 감")
""" + a
assert s.count(a) == 1; s = s.replace(a, b)
open(p, "w", encoding="utf-8").write(s); print("patched", p)
