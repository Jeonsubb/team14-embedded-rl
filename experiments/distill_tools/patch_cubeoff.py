import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
rep("""        self.carry_on = False
        self.carry_z_min = CARRY_Z_MIN_M
""", """        self.carry_on = False
        self.cube_offset = np.zeros(2, dtype=np.float64)  # --cube-offset-mm: 쥐기 전 카메라 큐브 위치 일괄 보정 (정책 좌표)
        self.carry_z_min = CARRY_Z_MIN_M
""")
rep("""        obs = self.build_obs(q, qd, cube_xy)
        sample = False
""", """        cube_obs = np.asarray(cube_xy, dtype=np.float64)[:2]
        if not self.carry_on and np.any(self.cube_offset != 0.0):
            cube_obs = cube_obs + self.cube_offset
        obs = self.build_obs(q, qd, cube_obs)
        sample = False
""")
rep("""        ctrl.carry_on = False
        print(f"[CALIB] 쥔 큐브 운반: """, """        ctrl.carry_on = False
        ctrl.cube_offset = np.array(getattr(args, "cube_offset_mm", [0.0, 0.0]), dtype=np.float64) * 1e-3
        if np.any(ctrl.cube_offset != 0.0):
            print(f"[CALIB] 큐브 위치 일괄 보정: 쥐기 전 카메라 큐브 위치를 정책에 ({ctrl.cube_offset[0]*1000:+.1f}, {ctrl.cube_offset[1]*1000:+.1f}) mm 옮겨 보여 줍니다", flush=True)
        print(f"[CALIB] 쥔 큐브 운반: """)
rep("""    p.add_argument("--carry-z-min-mm", """, """    p.add_argument("--cube-offset-mm", type=float, nargs=2, default=[0.0, 0.0], metavar=("DX", "DY"),
                   help="쥐기 전 카메라 큐브 위치를 정책에 이만큼 옮겨 보여 줌 (정책 좌표 mm, 실험용; 12-19 먼 오른쪽 45도 큐브는 턱 중심이 큐브보다 x +8~10 mm에서 닫힘)")
    p.add_argument("--carry-z-min-mm", """)
open(p, 'w', encoding='utf-8').write(s); print('patched', p)
