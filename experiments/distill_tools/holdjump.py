import csv, sys, glob, os
def f(x):
    try: return float(x)
    except: return float('nan')
for d in sys.argv[1:]:
  for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
    rows = [r for r in csv.DictReader(open(p)) if r['phase'] == 'policy']
    if not rows: continue
    # first long hold
    runs = []; cur = []
    for i, r in enumerate(rows):
        if r['hold'] == '1': cur.append(i)
        elif cur: runs.append(cur); cur = []
    if cur: runs.append(cur)
    runs = [h for h in runs if len(h) > 30]
    if not runs: continue
    i0 = runs[0][0]; pre = rows[i0 - 1]; first = rows[i0]; mid = rows[min(i0 + 8, runs[0][-1])]
    print(f"{os.path.basename(p)[6:-4]} cube0({f(rows[0]['cube_x_mm']):.0f},{f(rows[0]['cube_y_mm']):+.0f}) pre-grasp cam ({f(pre['cube_x_mm']):6.1f},{f(pre['cube_y_mm']):+6.1f})  FK at hold start ({f(first['cube_x_mm'])-f(pre['cube_x_mm']):+5.1f},{f(first['cube_y_mm'])-f(pre['cube_y_mm']):+5.1f})  0.5s later ({f(mid['cube_x_mm'])-f(pre['cube_x_mm']):+5.1f},{f(mid['cube_y_mm'])-f(pre['cube_y_mm']):+5.1f})")
