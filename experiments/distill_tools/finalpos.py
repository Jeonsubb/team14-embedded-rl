import cv2, csv, sys, os, glob, json, numpy as np
kit = '/Users/jeondonghun/embeded/team14-embedded-rl/jetson_kit_fold'; sys.path.insert(0, kit)
import jetson_runner as jr
h = json.load(open(os.path.join(kit, 'config/homography_lab410_20261208.json')))
H = np.array(h['H'], float); a, _, _ = jr.estimate_board_alignment(h)
tv = lambda xy: jr.PAN_AXIS_XY + jr._rot2(a) @ (np.asarray(xy) - jr.PAN_AXIS_XY)
g = tv(np.array(h['goal_center_robot_xy']))
def px2v(u, v):
    q = H @ [u, v, 1.0]; return tv(q[:2] / q[2])
for d in sys.argv[1:]:
  for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
    name = os.path.basename(p)[:-4]
    rows = list(csv.DictReader(open(p)))
    pol = [r for r in rows if r['phase'] == 'policy']
    if not pol: continue
    cap = cv2.VideoCapture(os.path.join(d, name + '.mp4')); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 2)); ok, fr = cap.read()
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (93, 90, 45), (119, 255, 255)); m[:60, :] = 0
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if cv2.contourArea(c) > 60]
    dur = float(pol[-1]['t_s']) - float(pol[0]['t_s'])
    c0 = (float(pol[0]['cube_x_mm']), float(pol[0]['cube_y_mm']))
    if not cs: print(f"{name[6:]} start({c0[0]:.0f},{c0[1]:+.0f}) {dur:4.1f}s  final: cube not visible"); continue
    c = max(cs, key=cv2.contourArea)
    box = cv2.boxPoints(cv2.minAreaRect(c))
    M = cv2.moments(c); u, v = M['m10'] / M['m00'], M['m01'] / M['m00']
    cen = (px2v(u, v) - g) * 1000
    corners = np.array([(px2v(*b) - g) * 1000 for b in box])
    margin = 25.0 - np.max(np.abs(corners))
    print(f"{name[6:]} start({c0[0]:.0f},{c0[1]:+.0f}) {dur:4.1f}s  final center rel goal ({cen[0]:+5.1f},{cen[1]:+5.1f}) mm  worst corner margin {margin:+5.1f} mm  {'IN' if margin >= 0 else 'OUT'}")
