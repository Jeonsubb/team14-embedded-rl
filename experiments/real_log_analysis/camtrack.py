import cv2, csv, sys, os, json, numpy as np
kit = '/Users/jeondonghun/embeded/team14-embedded-rl/jetson_kit_fold'; sys.path.insert(0, kit)
import jetson_runner as jr
h = json.load(open(os.path.join(kit, 'config/homography_lab410_20261208.json')))
H = np.array(h['H'], float); a, _, _ = jr.estimate_board_alignment(h)
tv = lambda xy: jr.PAN_AXIS_XY + jr._rot2(a) @ (np.asarray(xy) - jr.PAN_AXIS_XY)
g = tv(np.array(h['goal_center_robot_xy']))
def px2v(u, v):
    q = H @ [u, v, 1.0]; return tv(q[:2] / q[2])
d = sys.argv[1]; t_from = float(sys.argv[2])
for n in sys.argv[3:]:
    name = 'trial_20261219_' + n
    rows = list(csv.DictReader(open(os.path.join(d, name + '.csv'))))
    cap = cv2.VideoCapture(os.path.join(d, name + '.mp4'))
    t0 = next(float(r['t_s']) for r in rows if r['phase'] == 'policy'); print('==', n)
    last = -9
    for i, r in enumerate(rows):
        t = float(r['t_s']) - t0
        if t < t_from or t - last < 0.25: continue
        last = t
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
        if not ok: break
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (93, 90, 45), (119, 255, 255)); m[:60, :] = 0
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = [c for c in cs if cv2.contourArea(c) > 30]
        s = ''
        if cs:
            c = max(cs, key=cv2.contourArea); M = cv2.moments(c); u, v = M['m10'] / M['m00'], M['m01'] / M['m00']
            cen = (px2v(u, v) - g) * 1000; s = f"cam({cen[0]:+6.1f},{cen[1]:+6.1f}) area {cv2.contourArea(c):4.0f}"
        est = (float(r['cube_x_mm']) - g[0] * 1000, float(r['cube_y_mm']) - g[1] * 1000)
        print(f" t{t:5.1f} {r['phase'][:3]} ee({float(r['ee_x_mm'])-g[0]*1000:+6.1f},{float(r['ee_y_mm'])-g[1]*1000:+6.1f},{float(r['ee_z_mm']):5.1f}) q5 {float(r['q5']):.2f} hold {r['hold']} est({est[0]:+6.1f},{est[1]:+6.1f}) {s}")
