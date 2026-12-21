import cv2, csv, sys, os, glob, numpy as np
d, out = sys.argv[1], sys.argv[2]
tiles = []
for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
    name = os.path.basename(p)[:-4]
    rows = list(csv.DictReader(open(p)))
    pol = [i for i, r in enumerate(rows) if r['phase'] == 'policy']
    cap = cv2.VideoCapture(os.path.join(d, name + '.mp4'))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = pol[0] if pol else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx, n - 1)); ok, fr = cap.read()
    if not ok: print(name, 'read fail', idx, n); continue
    if not tiles: print('frame', fr.shape, 'nframes', n, 'rows', len(rows))
    c = cv2.resize(fr, (fr.shape[1] // 2, fr.shape[0] // 2))
    cv2.putText(c, name[12:], (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(c)
while len(tiles) % 5: tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i+5]) for i in range(0, len(tiles), 5)])
cv2.imwrite(os.path.join(out, 'first.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(grid.shape)
