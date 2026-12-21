import re, sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:80])
    s = s.replace(old, new)
def rep_re(pat, new):
    global s
    m = list(re.finditer(pat, s, flags=re.S | re.M))
    assert len(m) == 1, (len(m), pat[:80])
    s = s[:m[0].start()] + new + s[m[0].end():]

# 1) 성공 판정 상자 줄이기 (기본 0) 제거
rep_re(r"# 조교 답변\(12-10 Q5\): 성공은 큐브 밑면 전체가.*?SUCCESS_SHRINK_M = 0\.0\n", "")
# 2) 멈춤 판정: 한 가지 방식만 남김
rep_re(r"# 12-12 \(v16\): 멈춤 판정 변형\..*?STOP_MODE_DEFAULT = 2\n",
       "# 성공 정지 판정 (12-12 v16): 큐브 중심이 목표 중앙 16 mm(= 반폭 25 - 9) 안이면 놓은 상태 1초 뒤 멈춘다. 그 밖이면 큐브가 목표 축과\n"
       "# 나란해도 밑면이 걸치므로 바로 멈추지 않고, 정책이 놓고 위로 물러나거나(EE z > 60 mm) 턱이 3초 열려 있을 때 멈춘다 (조교 답변 Q5·Q6).\n")
# 3) 관절 속도 제한 주기: 항상 실제 루프 주기
rep_re(r"# 12-12 저녁: 실물 정책 루프는 약 16 Hz.*?LOOP_DT_MODE_DEFAULT = \"hybrid\"\nLOOP_DT_MAX_S = 0\.075\nLOOP_DT_NEAR_GOAL_M = 0\.050\n",
       "# 관절 속도 제한 주기 (12-12): 실물 정책 루프는 약 16 Hz(60 ms)라, 고정 50 ms로 계산하면 관절이 설계 속도(control.yaml)의 83%로만 움직인다.\n"
       "# 실제 루프 주기(50~75 ms로 자름)로 계산해 시뮬과 같은 rad/s로 움직인다.\n"
       "LOOP_DT_MAX_S = 0.075\n")
# 4) 조준 보정 (기본 0) 제거
rep("# 정책에 보여 줄 목표를 옮기는 조준 보정 (정책 좌표 mm). 시뮬 이득이 작아 기본은 끔 (--aim-offset-mm로 시험)\nAIM_OFFSET_MM = (0.0, 0.0)\n", "")
# 5) 먼 쪽 가장자리 회전 확대 제거 (학습 환경과 같은 2.58° 상한만 남김)
rep_re(r"# 12-11: 먼 쪽\(정책 좌표 x >= 315 mm\) 오른쪽 가장자리 큐브만 회전 상한을 키운다\..*?EDGE_ROT_FAR_MAX_RAD = 0\.0700\n", "")
# 6) 멈춤 탐색 제거
rep_re(r"# 멈춤 탐색 \(12-11 시뮬·하네스·실물 ddd4 분석\).*?STALL_EXPLORE_S = 3\.0[^\n]*\n", "")
# 7) 중력 처짐 보정 (기본 끔) 제거
rep_re(r"# 중력 처짐 보정 \(12-11 실물 ddd4 분석.*?return np\.clip\(SAG_K \* tau \+ SAG_C, 0\.0, SAG_MAX_RAD\)\n", "")
# 8) PolicyController 상태
rep("        self.stall_explore_s = 0.0  # run_ros2_live에서 --stall-explore-s로 정함 (자체 시험은 끔)\n        self.stall_hist, self.stall_left, self.stall_count = [], 0, 0\n", "")
rep("        # 정책 관측에만 쓰는 조준 보정 (성공 판정과 화면 표시는 goal_center 그대로)\n        self.aim_offset = np.zeros(3, dtype=np.float64)\n", "")
rep("        self.stall_hist = []\n        self.stall_left = 0\n        self.stall_count = 0\n", "")
rep("        gc = self.goal_center + self.aim_offset\n", "        gc = self.goal_center\n")
# 9) step(): 항상 정책 평균 행동
rep_re(r"        sample = False\n        if self\.stall_explore_s > 0\.0 and self\.policy\.log_std is not None:\n.*?                self\.stall_left -= 1\n        act = self\.policy\.predict\(obs, sample=sample\)",
       "        act = self.policy.predict(obs, sample=False)")
# 10) run_ros2_live 설정 출력
rep('    aim_mm = getattr(args, "aim_offset_mm", list(AIM_OFFSET_MM))\n    ctrl.aim_offset[:2] = np.array(aim_mm, dtype=np.float64) * 1e-3\n', "")
rep_re(r'    ctrl\.stall_explore_s = max\(0\.0, float\(getattr\(args, "stall_explore_s", STALL_EXPLORE_S\)\)\)\n.*?정책 분포에서 행동을 뽑음\'\}"\)\n', "")
rep_re(r"    if np\.any\(ctrl\.aim_offset != 0\.0\):\n.*?끄려면 --aim-offset-mm 0 0\)\"\)\n", "")
rep_re(r'    sag_comp = bool\(getattr\(args, "sag_comp", SAG_COMP\)\)\n[^\n]*\n', "")
rep("        if sag_comp:\n            q_out[1:4] -= predicted_sag(q_out)\n", "")
# 11) 가장자리 회전: 먼 쪽 확대 분기 제거
rep_re(r'        _edge_far_deg = max\(0\.0, float\(getattr\(args, "edge_rot_far_max_deg".*?edge_max_deg = _edge_far_deg[^\n]*\n', "")
# 12) 성공 판정 상자 줄이기
rep('        success_shrink = max(0.0, float(getattr(args, "success_shrink_mm", SUCCESS_SHRINK_M * 1000.0))) * 1e-3\n', "")
rep("ctrl.goal_half_width - success_shrink))", "ctrl.goal_half_width))")
# 13) 루프 주기: 항상 real
rep_re(r'        dt_mode = str\(getattr\(args, "loop_dt", LOOP_DT_MODE_DEFAULT\)\)\n        real_dt = dt_mode in \("real", "hybrid"\)\n        t_loop_prev = None\n        print\([^\n]*\n',
       "        t_loop_prev = None\n"
       "        print(f\"[CALIB] 관절 속도 제한 주기: 실제 루프 주기 ({dt * 1000:.0f}~{LOOP_DT_MAX_S * 1000:.0f} ms)\", flush=True)\n")
rep("            step_dt = float(np.clip(t_loop - t_loop_prev, dt, LOOP_DT_MAX_S)) if (real_dt and t_loop_prev is not None) else dt\n",
    "            step_dt = float(np.clip(t_loop - t_loop_prev, dt, LOOP_DT_MAX_S)) if t_loop_prev is not None else dt\n")
rep_re(r'            if dt_mode == "hybrid" and last_valid_xy is not None.*?\n                step_dt = dt  # [^\n]*\n', "")
# 14) 멈춤 판정 한 가지
rep('            if stop_ok and int(getattr(args, "stop_mode", STOP_MODE_DEFAULT)) == 2:\n', "            if stop_ok:\n")
# 15) 명령줄 옵션 제거
for pat in [r'    p\.add_argument\("--success-shrink-mm".*?\n(?=    p\.add_argument)',
            r'    p\.add_argument\("--loop-dt".*?\n(?=    p\.add_argument)',
            r'    p\.add_argument\("--stop-mode".*?\n(?=    p\.add_argument)',
            r'    p\.add_argument\("--sag-comp".*?\n(?=    p\.add_argument)',
            r'    p\.add_argument\("--no-sag-comp".*?\n(?=    p\.add_argument)',
            r'    p\.add_argument\("--stall-explore-s".*?\n(?=    p\.add_argument)',
            r'    p\.add_argument\("--aim-offset-mm".*?\n(?=    p\.add_argument)',
            r'    p\.add_argument\("--edge-rot-far-max-deg".*?\n(?=    p\.add_argument)']:
    rep_re(pat, "")
open(p, "w", encoding="utf-8").write(s)
print("ok")
