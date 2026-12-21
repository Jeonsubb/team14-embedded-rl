import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
rep("SLIP_RESTORE_S = 1.5 ", """# 쥔 큐브 운반 높이 (12-19 실물 fold7 8회 성공 로그): 쥔 뒤 0.4~0.8초 동안 큐브가 바닥 8 mm 안에 있는 채로 집게가 3~27 mm
# 움직였고(5회는 15 mm 넘게 끌림), 4회는 옮기는 도중 집게 높이가 쥘 때 높이(약 10 mm)까지 내려갔다. 목표 근처에서도 큐브를 내려놓은 채
# 3~7 mm(한 번 20 mm) 밀었다. 시뮬은 들기 전 20 mm 끌기를 허용해서 정책이 낮게 옮기는 법을 배웠다. 그래서 쥔 동안에는
# (1) 큐브가 CARRY_LIFT_M만큼 뜰 때까지 수평 명령을 쥔 자리에 묶고 (최대 CARRY_LIFT_MAX_S), (2) 쥔 큐브 위치가 목표 중심에서
# CARRY_RELEASE_R_M보다 멀면 집게 명령 높이를 CARRY_Z_MIN_M 이상으로 둔다 (성공 로그의 운반 중앙 높이 45 mm보다 낮음). 0이면 끔.
CARRY_Z_MIN_M = 0.035
CARRY_RELEASE_R_M = 0.015
CARRY_LIFT_M = 0.008
CARRY_LIFT_MAX_S = 0.8
SLIP_RESTORE_S = 1.5 """)
rep("""        self.aim_offset = np.zeros(3, dtype=np.float64)
""", """        self.aim_offset = np.zeros(3, dtype=np.float64)
        self.carry_on = False
        self.carry_z_min = CARRY_Z_MIN_M
        self.carry_release_r = CARRY_RELEASE_R_M
        self.carry_xy0 = np.zeros(2, dtype=np.float64)
        self.carry_z0 = 0.0
        self.carry_lift_left = 0
""")
rep("""    def build_obs(self, q: np.ndarray, qd: np.ndarray, cube_xy: np.ndarray) -> np.ndarray:
""", """    def carry_begin(self, q: np.ndarray) -> None:
        \"\"\"쥔 것으로 판단한 순간의 집게 위치를 기억한다 (들어 올리기 전 수평 이동 묶기 기준).\"\"\"
        ee, _, _, _ = self.kin.fk(q[:5])
        self.carry_xy0 = ee[:2].copy()
        self.carry_z0 = float(ee[2])
        self.carry_lift_left = int(round(CARRY_LIFT_MAX_S * self.hz))

    def build_obs(self, q: np.ndarray, qd: np.ndarray, cube_xy: np.ndarray) -> np.ndarray:
""")
rep("""            self.pitch_cmd = float(np.clip(self.pitch_cmd + act[3] * self.ee_delta_pitch, self.ee_pitch_low, self.ee_pitch_high))
""", """            if self.carry_on and self.carry_z_min > 0.0:
                # 쥔 큐브 운반: 목표 근처가 아니면 먼저 들어 올리고, 집게 명령 높이를 운반 높이 이상으로 둔다 (CARRY_* 설명 참고)
                if float(np.linalg.norm(np.asarray(cube_xy, dtype=np.float64)[:2] - self.goal_center[:2])) > self.carry_release_r:
                    if self.carry_lift_left > 0 and float(ee_act[2]) < self.carry_z0 + CARRY_LIFT_M:
                        self.ee_cmd[:2] = self.carry_xy0
                        self.carry_lift_left -= 1
                    else:
                        self.carry_lift_left = 0
                    z_top = self.ee_z_cmd_max if self.ee_z_cmd_max > 0.0 else float(self.ee_ws_high[2])
                    self.ee_cmd[2] = max(float(self.ee_cmd[2]), min(self.carry_z_min, z_top))
            self.pitch_cmd = float(np.clip(self.pitch_cmd + act[3] * self.ee_delta_pitch, self.ee_pitch_low, self.ee_pitch_high))
""")
rep("""                    hold_state["pre_xy"] = last_valid_xy.copy()
""", """                    hold_state["pre_xy"] = last_valid_xy.copy()
                    ctrl.carry_begin(q_h)
""")
rep("""            q_cmd, _ = ctrl.step(latest_q, latest_qd, last_valid_xy, dt=step_dt)
""", """            ctrl.carry_on = bool(hold_state["on"])
            q_cmd, _ = ctrl.step(latest_q, latest_qd, last_valid_xy, dt=step_dt)
""")
rep("""        area_gate = float(getattr(args, "area_gate", AREA_GATE_RATIO))
""", """        area_gate = float(getattr(args, "area_gate", AREA_GATE_RATIO))
        ctrl.carry_z_min = max(0.0, float(getattr(args, "carry_z_min_mm", CARRY_Z_MIN_M * 1000.0))) * 1e-3
        ctrl.carry_release_r = max(0.0, float(getattr(args, "carry_release_r_mm", CARRY_RELEASE_R_M * 1000.0))) * 1e-3
        ctrl.carry_on = False
        print(f"[CALIB] 쥔 큐브 운반: {'끔' if ctrl.carry_z_min <= 0 else f'큐브가 {CARRY_LIFT_M*1000:.0f} mm 뜰 때까지 수평 이동 묶기(최대 {CARRY_LIFT_MAX_S:.1f}s), 목표 {ctrl.carry_release_r*1000:.0f} mm 밖에서는 집게 높이 {ctrl.carry_z_min*1000:.0f} mm 이상'}", flush=True)
""")
rep("""    p.add_argument("--slip-restore-s", """, """    p.add_argument("--carry-z-min-mm", type=float, default=CARRY_Z_MIN_M * 1000.0,
                   help="쥔 큐브를 옮길 때 집게 명령 최저 높이 mm (먼저 들어 올리기 포함, 0이면 12-19 오전과 같음)")
    p.add_argument("--carry-release-r-mm", type=float, default=CARRY_RELEASE_R_M * 1000.0,
                   help="쥔 큐브가 목표 중심에서 이 거리 안이면 운반 높이 제한을 풀어 내려놓게 한다 mm")
    p.add_argument("--slip-restore-s", """)
open(p, 'w', encoding='utf-8').write(s); print('patched', p)
