"""fold9 실행기에서 놓기 보정 상수(--hold-shift-mm)를 완전히 빼고, 시작 줄 출력에 실제 인식 방식을 보여 준다. 사용: strip_shift.py <jetson_runner.py> <대안 가중치 이름>"""
import sys, re
p, alt = sys.argv[1], sys.argv[2]; s = open(p, encoding="utf-8").read()
def rm(old, new=""):
    global s
    assert s.count(old) == 1, old[:80]
    s = s.replace(old, new)
i = s.index("# 쥔 큐브 추정 보정 (입력 보정)"); j = s.index("HOLD_RADIAL_SHIFT_M = 0.0045\n") + len("HOLD_RADIAL_SHIFT_M = 0.0045\n")
s = s[:i] + s[j:]
rm('        hold_shift_m = max(0.0, float(getattr(args, "hold_shift_mm", HOLD_RADIAL_SHIFT_M * 1000.0))) * 1e-3\n')
i = s.index('        print(f"[CALIB] 쥔 큐브 추정 보정:'); j = s.index("\n", i) + 1; s = s[:i] + s[j:]
rm('            if hold_shift_m > 0.0:\n                _u = c_hold[:2] - PAN_AXIS_XY\n                _sh = hold_shift_m * _u / max(float(np.linalg.norm(_u)), 1e-6)\n            else:\n                _sh = np.zeros(2)\n')
assert s.count('                    hold_state["c_firm"][:2] += _sh\n') == 2
s = s.replace('                    hold_state["c_firm"][:2] += _sh\n', '')
rm('last_valid_xy = xy_hold + _sh', 'last_valid_xy = xy_hold.copy()')
i = s.index('    p.add_argument("--hold-shift-mm"'); j = s.index("\n", s.index("\n", i) + 1) + 1; s = s[:i] + s[j:]
rm(" | detector={args.detector}\"", " | 인식={'YOLO만' if yolo_only else ('YOLO + 박스 안 HSV' if yolo is not None else 'HSV 점검 모드')}\"")
s = s.replace("models/actor_weights_dst17a.npz", f"models/{alt}")
s = s.replace("끌림 줄이기 대안 가중치는", "이전(fold8) 가중치는")
assert not re.search(r"\b_sh\b", s) and "hold_shift" not in s and "HOLD_RADIAL" not in s
open(p, "w", encoding="utf-8").write(s); print("stripped", p)
