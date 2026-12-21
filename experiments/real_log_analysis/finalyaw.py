import cv2, csv, sys, os, glob, json, numpy as np
kit = '/Users/jeondonghun/embeded/team14-embedded-rl/jetson_kit_fold'; sys.path.insert(0, kit)
import jetson_runner as jr
h = json.load(open(os.path.join(kit, 'config/homography_lab410_20261208.json')))
H = np.array(h['H'], float); a, _, _ = jr.estimate_board_alignment(h)
tv = lambda xy: jr.PAN_AXIS_XY + jr._rot2(a) @ (np.asarray(xy) - jr.PAN_AXIS_XY)
g = tv(np.array(h['goal_center_robot_xy']))
for p in sorted(glob.glob(os.path.join(sys.argv[1], 'trial_*.csv'))):
    name = os.path.basename(p)[:-4]
    cap = cv2.VideoCapture(os.path.join(sys.argv[1], name + '.mp4')); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 2)); ok, fr = cap.read()
    m = cv2.inRange(cv2.cvtColor(fr, cv2.COLOR_BGR2HSV), (93, 90, 45), (119, 255, 255)); m[:60, :] = 0
    cs = [c for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) > 60]
    c = max(cs, key=cv2.contourArea); M = cv2.moments(c); u, v = M['m10'] / M['m00'], M['m01'] / M['m00']
    # 꼭짓점을 작업판 좌표로 옮겨 각도 계산
    box = cv2.boxPoints(cv2.minAreaRect(c))
    P = np.array([tv((H @ [x, y, 1.0])[:2] / (H @ [x, y, 1.0])[2]) for x, y in box])
    e = P[1] - P[0]; yaw = np.degrees(np.arctan2(e[1], e[0])) % 90; yaw = yaw - 90 if yaw > 45 else yaw
    q = H @ [u, v, 1.0]; cen = (tv(q[:2] / q[2]) - g) * 1000
    half = 12.5 * (abs(np.cos(np.radians(yaw))) + abs(np.sin(np.radians(yaw))))
    margin = 25 - (max(abs(cen[0]), abs(cen[1])) + half)
    print(f"{name[15:]} center ({cen[0]:+5.1f},{cen[1]:+5.1f}) yaw {yaw:+5.1f} -> footprint margin {margin:+5.1f} mm | with -4.5 x shift {25 - (max(abs(cen[0]-4.5), abs(cen[1])) + half):+5.1f}")
