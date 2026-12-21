import cv2, csv, sys, os, glob, json, numpy as np
kit = '/Users/jeondonghun/embeded/team14-embedded-rl/jetson_kit_fold'; sys.path.insert(0, kit)
import jetson_runner as jr
h = json.load(open(os.path.join(kit, 'config/homography_lab410_20261208.json')))
H = np.array(h['H'], float); a, _, _ = jr.estimate_board_alignment(h)
tv = lambda xy: jr.PAN_AXIS_XY + jr._rot2(a) @ (np.asarray(xy) - jr.PAN_AXIS_XY)
g = tv(np.array(h['goal_center_robot_xy']))
print('goal virt', g * 1000)
def px2v(u, v):
    q = H @ [u, v, 1.0]; return tv(q[:2] / q[2])
def f(x):
    try: return float(x)
    except: return float('nan')
d = sys.argv[1]
for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
    name = os.path.basename(p)[:-4]
    rows = list(csv.DictReader(open(p)))
    pol = [r for r in rows if r['phase'] == 'policy']
    # last hold row: FK estimate at release
    hr = [r for r in pol if r['hold'] == '1']
    est = (np.array([f(hr[-1]['cube_x_mm']), f(hr[-1]['cube_y_mm'])]) - g * 1000) if hr else None
    cap = cv2.VideoCapture(os.path.join(d, name + '.mp4')); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 2)); ok, fr = cap.read()
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (93, 90, 45), (119, 255, 255)); m[:60, :] = 0
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if cv2.contourArea(c) > 60]
    c = max(cs, key=cv2.contourArea); M = cv2.moments(c); u, v = M['m10'] / M['m00'], M['m01'] / M['m00']
    cen = (px2v(u, v) - g) * 1000
    c0 = (f(pol[0]['cube_x_mm']), f(pol[0]['cube_y_mm']))
    print(f"{name[6:]} start({c0[0]:.0f},{c0[1]:+.0f}) FKest@release ({est[0]:+5.1f},{est[1]:+5.1f}) camera ({cen[0]:+5.1f},{cen[1]:+5.1f}) diff ({est[0]-cen[0]:+5.1f},{est[1]-cen[1]:+5.1f})")
