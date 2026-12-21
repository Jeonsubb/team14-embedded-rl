"""시작 프레임(정책 시작 직후, 팔 접힘)에서 큐브 실제 위치(작업판 좌표) + 실행기 추정(CSV 정책 좌표)과 비교. 사용: python -I f9ana2.py <dir> <in.jsonl> <out.jsonl>"""
import cv2, csv, sys, os, json, math, numpy as np
kit = '/Users/jeondonghun/embeded/team14-embedded-rl/jetson_kit_fold9'; sys.path.insert(0, kit)
import jetson_runner as jr
h = json.load(open(os.path.join(kit, 'config/homography_lab410_20261208.json')))
H = np.array(h['H'], float); a, _, _ = jr.estimate_board_alignment(h)
tv = lambda xy: jr.PAN_AXIS_XY + jr._rot2(a) @ (np.asarray(xy, float) - jr.PAN_AXIS_XY)
def px2v(u, v):
    q = H @ [u, v, 1.0]; return tv(q[:2] / q[2])
out = open(sys.argv[3], 'w')
for l in open(sys.argv[2]):
    R = json.loads(l); name = 'trial_' + R['name']
    rows = list(csv.DictReader(open(os.path.join(sys.argv[1], name + '.csv'))))
    pol = [i for i, r in enumerate(rows) if r['phase'] == 'policy']
    if not pol: out.write(json.dumps(R) + '\n'); continue
    cap = cv2.VideoCapture(os.path.join(sys.argv[1], name + '.mp4')); cap.set(cv2.CAP_PROP_POS_FRAMES, pol[0]); ok, fr = cap.read()
    m = cv2.inRange(cv2.cvtColor(fr, cv2.COLOR_BGR2HSV), (93, 90, 45), (119, 255, 255)); m[:60, :] = 0
    cs = [c for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) > 60]
    if cs:
        c = max(cs, key=cv2.contourArea); M = cv2.moments(c); T = px2v(M['m10'] / M['m00'], M['m01'] / M['m00'])
        R['true0'] = [round(float(T[0] * 1000), 1), round(float(T[1] * 1000), 1)]
        P = np.array(R['cube0']) / 1000
        dT, dP = T - jr.PAN_AXIS_XY, P - jr.PAN_AXIS_XY
        R['ang_diff_deg'] = round(float(np.degrees(np.arctan2(dP[1], dP[0]) - np.arctan2(dT[1], dT[0]))), 2)
        R['rad_err_mm'] = round(float((np.linalg.norm(dP) - np.linalg.norm(dT)) * 1000), 1)
        for cap_deg, k in ((2.58, 'edge_exp_258'), (4.01, 'edge_exp_401')):
            mx = math.radians(2.58) if (cap_deg == 4.01 and T[0] < 0.315) else math.radians(cap_deg)
            R[k] = round(math.degrees(jr.edge_rotation_rad(T, -0.040, mx)), 2)
    out.write(json.dumps(R) + '\n')
print('ok')
