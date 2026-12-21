import cv2, csv, sys, os, numpy as np
d, name, out = sys.argv[1], sys.argv[2], sys.argv[3]
times = [float(x) for x in sys.argv[4].split(',')]
x0, y0, w, h = [int(v) for v in sys.argv[5].split(',')]
rows = list(csv.DictReader(open(os.path.join(d, name + '.csv'))))
cap = cv2.VideoCapture(os.path.join(d, name + '.mp4'))
pol0 = next(float(r['t_s']) for r in rows if r['phase'] == 'policy')
tiles = []
for t in times:
    idx = min(range(len(rows)), key=lambda i: abs(float(rows[i]['t_s']) - pol0 - t))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, fr = cap.read()
    c = cv2.resize(fr[y0:y0+h, x0:x0+w], (w*3, h*3), interpolation=cv2.INTER_CUBIC)
    r = rows[idx]
    cv2.putText(c, f"t={t:.1f} z={float(r['ee_z_mm']):.0f} jaw={float(r['q5']):.2f}", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(c)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)])
p = os.path.join(out, name + '_crop.jpg'); cv2.imwrite(p, grid, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p, grid.shape)
