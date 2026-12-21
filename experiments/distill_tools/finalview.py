import cv2, csv, sys, os, glob, numpy as np
d, out, tag = sys.argv[1], sys.argv[2], sys.argv[3]
tiles = []
for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
    name = os.path.basename(p)[:-4]
    rows = list(csv.DictReader(open(p)))
    if not rows: continue
    cap = cv2.VideoCapture(os.path.join(d, name + '.mp4'))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 2)); ok, fr = cap.read()
    if not ok: continue
    # find magenta goal box
    m = (fr[:, :, 0] > 200) & (fr[:, :, 1] < 80) & (fr[:, :, 2] > 200)
    ys, xs = np.nonzero(m[40:, :]); ys = ys + 40
    cx, cy = (int(np.median(xs)), int(np.median(ys))) if len(xs) > 20 else (330, 140)
    c = fr[max(0, cy-60):cy+60, max(0, cx-60):cx+60]
    c = cv2.resize(c, (240, 240), interpolation=cv2.INTER_CUBIC)
    pol = [r for r in rows if r['phase'] == 'policy']
    dur = float(pol[-1]['t_s']) - float(pol[0]['t_s']) if pol else 0
    cv2.putText(c, f"{name[15:]} {dur:.1f}s", (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(c)
while len(tiles) % 5: tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i+5]) for i in range(0, len(tiles), 5)])
cv2.imwrite(os.path.join(out, f'final_{tag}.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 88]); print(grid.shape)
