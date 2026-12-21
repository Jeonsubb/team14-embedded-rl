import cv2, csv, sys, os
d, name, out = sys.argv[1], sys.argv[2], sys.argv[3]
times = [float(x) for x in sys.argv[4].split(',')]
rows = list(csv.DictReader(open(os.path.join(d, name + '.csv'))))
cap = cv2.VideoCapture(os.path.join(d, name + '.mp4'))
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); print('frames', n, 'rows', len(rows))
pol0 = next(float(r['t_s']) for r in rows if r['phase'] == 'policy')
os.makedirs(out, exist_ok=True)
imgs = []
for t in times:
    idx = min(range(len(rows)), key=lambda i: abs(float(rows[i]['t_s']) - pol0 - t))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, fr = cap.read()
    if not ok: print('fail', t); continue
    cv2.putText(fr, f"pol t={t:.1f}", (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    imgs.append(fr)
# 2 columns grid
import numpy as np
while len(imgs) % 2: imgs.append(np.zeros_like(imgs[0]))
grid = np.vstack([np.hstack(imgs[i:i+2]) for i in range(0, len(imgs), 2)])
p = os.path.join(out, name + '_grid.jpg'); cv2.imwrite(p, grid, [cv2.IMWRITE_JPEG_QUALITY, 80]); print(p, grid.shape)
