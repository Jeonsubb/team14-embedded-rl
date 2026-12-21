import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
rep("CARRY_Z_MIN_M = 0.035\n", """CARRY_Z_MIN_M = 0.035
# 옆으로 쓸기 방지 (12-19 실물 오른쪽 큐브 7회 모두): 정책이 큐브보다 왼쪽으로 약 25 mm 벗어난 채(열린 오른쪽 턱이 큐브 바로 위)
# 집게 높이 34~43 mm까지 먼저 내려간 뒤 초당 60~110 mm로 오른쪽으로 옮겨 턱으로 큐브를 쳤다 (가운데·왼쪽은 70 mm 높이에서 맞춘 뒤 내려옴,
# 시뮬에서도 오른쪽에서만 크게 휨). 집게가 열려 있고 큐브 근처에서 턱 중점이 큐브와 닫는 방향으로 SWEEP_ON_M보다 벗어나 있으면
# 집게 명령 높이를 SWEEP_Z_M 이상으로 두고, 그보다 낮으면 먼저 올라갈 때까지 수평 명령을 묶는다. SWEEP_OFF_M 안으로 맞추면 풀려서
# 정책대로 내려간다. 한 번에 SWEEP_MAX_S보다 오래 걸리면 그 접근에서는 풀어 준다 (맴돌기 방지). --sweep-z-mm 0이면 끔.
SWEEP_Z_M = 0.050
SWEEP_ON_M = 0.010
SWEEP_OFF_M = 0.007
SWEEP_NEAR_M = 0.045
SWEEP_GOAL_R_M = 0.050
SWEEP_LIFT_SLACK_M = 0.008
SWEEP_JAW_OPEN_RAD = 0.45
SWEEP_MAX_S = 2.5
""")
rep("""        self.carry_z_min = CARRY_Z_MIN_M
""", """        self.carry_z_min = CARRY_Z_MIN_M
        self.sweep_z = SWEEP_Z_M
        self.sweep_on = False
        self.sweep_steps = 0
        self.sweep_block = False
        self.sweep_count = 0
""")
rep("""            self.pitch_cmd = float(np.clip(self.pitch_cmd + act[3] * self.ee_delta_pitch, self.ee_pitch_low, self.ee_pitch_high))
""", """            if self.sweep_z > 0.0 and not self.carry_on:
                self._sweep_guard(q, cube_xy, ee_act)
            self.pitch_cmd = float(np.clip(self.pitch_cmd + act[3] * self.ee_delta_pitch, self.ee_pitch_low, self.ee_pitch_high))
""")
rep("""    def build_obs(self, q: np.ndarray, qd: np.ndarray, cube_xy: np.ndarray) -> np.ndarray:
""", """    def _sweep_guard(self, q: np.ndarray, cube_xy: np.ndarray, ee_act: np.ndarray) -> None:
        \"\"\"열린 집게가 큐브 높이에서 옆으로 쓸며 큐브를 치지 않게 한다 (SWEEP_* 설명 참고).\"\"\"
        cxy = np.asarray(cube_xy, dtype=np.float64)[:2]
        _, _, gm, _ = self.kin.jaw_pads(q)
        rel = cxy - np.asarray(gm, dtype=np.float64)[:2]
        near = float(np.linalg.norm(rel)) < SWEEP_NEAR_M and float(np.linalg.norm(cxy - self.goal_center[:2])) > SWEEP_GOAL_R_M
        if float(q[5]) < SWEEP_JAW_OPEN_RAD or not near:
            self.sweep_on, self.sweep_steps = False, 0
            if not near:
                self.sweep_block = False  # 큐브에서 멀어지거나 닫으면 다음 접근에서 다시 쓴다
            if float(q[5]) < SWEEP_JAW_OPEN_RAD:
                self.sweep_block = False
            return
        if self.sweep_block:
            return
        _, _, cls, _ = self.kin.fk(q[:5])
        c2 = np.asarray(cls, dtype=np.float64)[:2]
        c2 = c2 / (float(np.linalg.norm(c2)) + 1e-9)
        lat = abs(float(rel @ c2))
        if not self.sweep_on and lat > SWEEP_ON_M and float(ee_act[2]) < self.sweep_z + 0.02:
            self.sweep_on, self.sweep_steps = True, 0
            self.sweep_count += 1
        elif self.sweep_on and lat < SWEEP_OFF_M:
            self.sweep_on = False
        if not self.sweep_on:
            return
        self.sweep_steps += 1
        if self.sweep_steps > int(round(SWEEP_MAX_S * self.hz)):
            self.sweep_on, self.sweep_block = False, True
            return
        if float(ee_act[2]) < self.sweep_z - SWEEP_LIFT_SLACK_M:
            self.ee_cmd[:2] = ee_act[:2]  # 낮은 곳에서는 옆으로 옮기기 전에 먼저 올린다
        self.ee_cmd[2] = max(float(self.ee_cmd[2]), self.sweep_z)

    def build_obs(self, q: np.ndarray, qd: np.ndarray, cube_xy: np.ndarray) -> np.ndarray:
""")
rep("""        ctrl.carry_on = False
        ctrl.cube_offset = """, """        ctrl.carry_on = False
        ctrl.sweep_z = max(0.0, float(getattr(args, "sweep_z_mm", SWEEP_Z_M * 1000.0))) * 1e-3
        ctrl.sweep_on, ctrl.sweep_block, ctrl.sweep_steps, ctrl.sweep_count = False, False, 0, 0
        print(f"[CALIB] 옆으로 쓸기 방지: {'끔' if ctrl.sweep_z <= 0 else f'열린 턱 중점이 큐브와 옆으로 {SWEEP_ON_M*1000:.0f} mm 넘게 어긋나면 집게 높이 {ctrl.sweep_z*1000:.0f} mm 이상에서 맞춘 뒤 내려감'}", flush=True)
        ctrl.cube_offset = """)
rep("""    p.add_argument("--carry-z-min-mm", """, """    p.add_argument("--sweep-z-mm", type=float, default=SWEEP_Z_M * 1000.0,
                   help="열린 집게가 큐브 옆으로 어긋나 있으면 이 높이(mm) 위에서 맞춘 뒤 내려가게 함 (0이면 끔)")
    p.add_argument("--carry-z-min-mm", """)
open(p, 'w', encoding='utf-8').write(s); print('patched', p)
