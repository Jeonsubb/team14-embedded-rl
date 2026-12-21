import cv2, csv, sys, os, glob, numpy as np
d, out = sys.argv[1], sys.argv[2]
tiles = []
for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
    name = os.path.basename(p)[:-4]
    rows = list(csv.DictReader(open(p)))
    pol = [i for i, r in enumerate(rows) if r['phase'] == 'policy']
    cap = cv2.VideoCapture(os.path.join(d, name + '.mp4'))
    cap.set(cv2.CAP_PROP_POS_FRAMES, pol[0]); ok, fr = cap.read()
    b, g, r = [fr[:, :, k].astype(int) for k in range(3)]
    m = ((b - r) > 50) & ((b - g) > 15)
    m[:40] = False
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cx, cy = cen[k]
    ys, xs = np.nonzero(lab == k)
    rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    ang = rect[2] % 90; ang = ang - 90 if ang > 45 else ang
    cx, cy = int(cx), int(cy)
    c = fr[max(0, cy-25):cy+25, max(0, cx-25):cx+25]
    c = cv2.resize(c, (200, 200), interpolation=cv2.INTER_CUBIC)
    cv2.putText(c, f"{name[12:]} {ang:+.0f}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    tiles.append(c); print(name, (cx, cy), 'area', st[k, cv2.CC_STAT_AREA], 'yaw_img', round(ang, 1), 'cube', rows[pol[0]]['cube_x_mm'], rows[pol[0]]['cube_y_mm'])
while len(tiles) % 5: tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i+5]) for i in range(0, len(tiles), 5)])
cv2.imwrite(os.path.join(out, 'cubeyaw.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
