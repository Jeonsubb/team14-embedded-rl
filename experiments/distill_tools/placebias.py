import cv2, csv, sys, os, glob, json, numpy as np
kit = '/Users/jeondonghun/embeded/team14-embedded-rl/jetson_kit_fold'; sys.path.insert(0, kit)
import jetson_runner as jr
h = json.load(open(os.path.join(kit, 'config/homography_lab410_20261208.json')))
H = np.array(h['H'], float); a, _, _ = jr.estimate_board_alignment(h)
P = jr.PAN_AXIS_XY
tv = lambda xy, ang: P + jr._rot2(ang) @ (np.asarray(xy) - P)
g_robot = np.array(h['goal_center_robot_xy'])
def cube_px(fr):
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV); m = cv2.inRange(hsv, (93, 90, 45), (119, 255, 255)); m[:60, :] = 0
    cs = [c for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) > 60]
    if not cs: return None
    c = max(cs, key=cv2.contourArea); M = cv2.moments(c); return M['m10'] / M['m00'], M['m01'] / M['m00']
def px2r(uv):
    q = H @ [uv[0], uv[1], 1.0]; return q[:2] / q[2]
for d in sys.argv[1:]:
  for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
    name = os.path.basename(p)[:-4]; rows = list(csv.DictReader(open(p)))
    pol = [r for r in rows if r['phase'] == 'policy']
    if not pol or float(pol[-1]['t_s']) - float(pol[0]['t_s']) > 28: continue
    cap = cv2.VideoCapture(os.path.join(d, name + '.mp4')); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 2); ok, f0 = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, n - 2); ok, f1 = cap.read()
    u0, u1 = cube_px(f0), cube_px(f1)
    if u0 is None or u1 is None: continue
    c0_board = tv(px2r(u0), a)                       # 회전 전 정책 좌표 (작업판 정렬)
    c0_pol = np.array([float(pol[0]['cube_x_mm']), float(pol[0]['cube_y_mm'])]) / 1000
    ev = np.arctan2(*(c0_pol - P)[::-1]) - np.arctan2(*(c0_board - P)[::-1])
    g_b = tv(g_robot, a); g_p = tv(g_b, ev)          # 목표: 작업판 정렬 / 가장자리 회전 뒤
    end_p = np.array([float(pol[-1]['cube_x_mm']), float(pol[-1]['cube_y_mm'])]) / 1000
    end_b = tv(end_p, -ev)                            # 실행기가 믿는 마지막 위치를 작업판 정렬 좌표로
    cam_b = tv(px2r(u1), a)
    print(f"{name[6:]} edge {np.degrees(ev):+5.2f}deg | runner-belief rel goal ({(end_b-g_b)[0]*1000:+5.1f},{(end_b-g_b)[1]*1000:+5.1f}) | camera final rel goal ({(cam_b-g_b)[0]*1000:+5.1f},{(cam_b-g_b)[1]*1000:+5.1f}) | belief-camera ({(end_b-cam_b)[0]*1000:+5.1f},{(end_b-cam_b)[1]*1000:+5.1f})")
