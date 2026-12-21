import cv2, csv, sys, os, glob, numpy as np
d, out = sys.argv[1], sys.argv[2]
tiles = []
for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
    name = os.path.basename(p)[:-4]
    rows = list(csv.DictReader(open(p)))
    pol = [i for i, r in enumerate(rows) if r['phase'] == 'policy']
    if not pol: continue
    cap = cv2.VideoCapture(os.path.join(d, name + '.mp4'))
    got = None
    for idx in pol[15:60]:
        if rows[idx]['det_used'] != '1': continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, fr = cap.read()
        if not ok: continue
        m = (fr[:, :, 1] > 200) & (fr[:, :, 0] < 80) & (fr[:, :, 2] < 80)
        ys, xs = np.nonzero(m[60:, :]); 
        if len(xs) < 10: continue
        cx, cy = int(np.median(xs)), int(np.median(ys)) + 60
        # use an earlier/later frame without the circle? take same frame
        got = (fr, cx, cy, idx); break
    if got is None: print(name, 'no cube'); continue
    fr, cx, cy, idx = got
    # take frame 2 rows later to reduce overlap? circle drawn every frame; crop larger
    c = fr[max(0, cy-40):cy+40, max(0, cx-40):cx+40]
    c = cv2.resize(c, (240, 240), interpolation=cv2.INTER_CUBIC)
    cv2.putText(c, name[6:], (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.putText(c, f"({float(rows[idx]['cube_x_mm']):.0f},{float(rows[idx]['cube_y_mm']):+.0f})", (3, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(c); print(name, cx, cy)
while len(tiles) % 5: tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i+5]) for i in range(0, len(tiles), 5)])
cv2.imwrite(os.path.join(out, 'cubes.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
