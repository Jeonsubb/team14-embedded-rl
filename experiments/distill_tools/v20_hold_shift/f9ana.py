"""fold9 실물 로그 분석 (데이터로만 읽음). 사용: python -I f9ana.py <dir> <tag> <out.jsonl>
 CSV: 시작 위치·가장자리 회전·쥐기·성공 정지·시간, 영상 마지막 프레임: 놓인 큐브 실제 위치·각도·밑면 여유, 정책 시작 프레임: 시작 각도"""
import cv2, csv, sys, os, glob, json, math, numpy as np
kit = '/Users/jeondonghun/embeded/team14-embedded-rl/jetson_kit_fold9'; sys.path.insert(0, kit)
import jetson_runner as jr
h = json.load(open(os.path.join(kit, 'config/homography_lab410_20261208.json')))
H = np.array(h['H'], float); a, _, _ = jr.estimate_board_alignment(h)
tv = lambda xy: jr.PAN_AXIS_XY + jr._rot2(a) @ (np.asarray(xy, float) - jr.PAN_AXIS_XY)
g = tv(np.array(h['goal_center_robot_xy']))
def px2v(u, v):
    q = H @ [u, v, 1.0]; return tv(q[:2] / q[2])
def cube_in_frame(fr):
    m = cv2.inRange(cv2.cvtColor(fr, cv2.COLOR_BGR2HSV), (93, 90, 45), (119, 255, 255)); m[:60, :] = 0
    cs = [c for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) > 60]
    if not cs: return None
    c = max(cs, key=cv2.contourArea); M = cv2.moments(c); u, v = M['m10'] / M['m00'], M['m01'] / M['m00']
    P = np.array([px2v(x, y) for x, y in cv2.boxPoints(cv2.minAreaRect(c))])
    e = P[1] - P[0]; yaw = np.degrees(np.arctan2(e[1], e[0])) % 90; yaw = yaw - 90 if yaw > 45 else yaw
    return px2v(u, v), yaw, cv2.contourArea(c)
f = lambda x: float(x) if x not in ('', 'nan') else float('nan')
out = open(sys.argv[3], 'w')
for p in sorted(glob.glob(os.path.join(sys.argv[1], 'trial_*.csv'))):
    name = os.path.basename(p)[:-4]; rows = list(csv.DictReader(open(p)))
    ph = [r['phase'] for r in rows]; R = {'name': name[6:], 'kit': sys.argv[2], 'n': len(rows)}
    obs = [r for r in rows if r['phase'] == 'observe']; pol = [r for r in rows if r['phase'] == 'policy']; ret = [r for r in rows if r['phase'] == 'return']
    R['phases'] = '>'.join([x for i, x in enumerate(ph) if i == 0 or ph[i - 1] != x])
    if not pol: out.write(json.dumps(R) + '\n'); continue
    c_obs = (f(obs[-1]['cube_x_mm']), f(obs[-1]['cube_y_mm'])) if obs and not math.isnan(f(obs[-1]['cube_x_mm'])) else None
    c_pol = (f(pol[0]['cube_x_mm']), f(pol[0]['cube_y_mm']))
    R['cube0'] = c_obs or c_pol
    # 가장자리 회전: 관측 좌표 -> 정책 좌표 사이 팬 축 중심 회전각
    if c_obs:
        d0 = np.array(c_obs) / 1000 - jr.PAN_AXIS_XY; d1 = np.array(c_pol) / 1000 - jr.PAN_AXIS_XY
        R['edge_deg'] = round(float(np.degrees(np.arctan2(d1[1], d1[0]) - np.arctan2(d0[1], d0[0]))), 2)
    t_pol0, t_pol1 = f(pol[0]['t_s']), f(pol[-1]['t_s'])
    R['t_policy0'] = round(t_pol0, 1); R['t_end'] = round(t_pol1, 1)
    R['end_kind'] = ('success_stop' if t_pol1 < 29.7 else 'timeout') if ret else 'ctrl_c'
    hold = [int(r['hold']) for r in pol]
    R['n_hold'] = sum(1 for i in range(len(hold)) if hold[i] and (i == 0 or not hold[i - 1]))
    R['t_hold1'] = round(f(pol[hold.index(1)]['t_s']), 1) if 1 in hold else None
    R['est_end'] = (round(f(pol[-1]['cube_x_mm']), 1), round(f(pol[-1]['cube_y_mm']), 1))
    R['loop_ms'] = round(float(np.median([f(r['loop_ms']) for r in pol])), 1)
    R['det_used'] = sum(int(r['det_used']) for r in pol); R['det_valid'] = sum(int(r['det_valid']) for r in pol)
    # 쥔 채 정지(3 mm 안 1초 이상) 최대 길이
    ee = np.array([[f(r['ee_x_mm']), f(r['ee_y_mm']), f(r['ee_z_mm'])] for r in pol]); ts = np.array([f(r['t_s']) for r in pol])
    best = 0.0; i0 = 0
    for i in range(len(pol)):
        while np.linalg.norm(ee[i] - ee[i0]) > 3.0: i0 += 1
        if hold[i] and hold[i0]: best = max(best, ts[i] - ts[i0])
    R['hold_still_s'] = round(float(best), 1)
    cap = cv2.VideoCapture(os.path.join(sys.argv[1], name + '.mp4')); nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ip = rows.index(pol[0]); cap.set(cv2.CAP_PROP_POS_FRAMES, ip); ok, fr = cap.read()
    s = cube_in_frame(fr) if ok else None
    if s: R['yaw0'] = round(float(s[1]), 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, nf - 2)); ok, fr = cap.read()
    s = cube_in_frame(fr) if ok else None
    if s:
        cen = (s[0] - g) * 1000; yaw = s[1]; half = 12.5 * (abs(math.cos(math.radians(yaw))) + abs(math.sin(math.radians(yaw))))
        R['final'] = (round(float(cen[0]), 1), round(float(cen[1]), 1)); R['final_yaw'] = round(float(yaw), 1)
        R['margin'] = round(float(25 - (max(abs(cen[0]), abs(cen[1])) + half)), 1); R['area'] = round(float(s[2]))
    out.write(json.dumps(R) + '\n')
print('done', sys.argv[2])
