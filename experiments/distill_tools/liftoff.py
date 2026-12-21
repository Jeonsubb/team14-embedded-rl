import csv, sys, glob, os, math
def f(x):
    try: return float(x)
    except: return float('nan')
for d in sys.argv[1:]:
  for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
    rows = [r for r in csv.DictReader(open(p)) if r['phase'] == 'policy']
    if not rows: continue
    t0 = f(rows[0]['t_s'])
    # real holds: hold run >= 2 s
    runs = []; cur = []
    for r in rows:
        if r['hold'] == '1': cur.append(r)
        elif cur: runs.append(cur); cur = []
    if cur: runs.append(cur)
    runs = [h for h in runs if f(h[-1]['t_s']) - f(h[0]['t_s']) > 2.0]
    if not runs: continue
    h = runs[0]; e0 = (f(h[0]['ee_x_mm']), f(h[0]['ee_y_mm'])); z0 = f(h[0]['ee_z_mm'])
    low = [r for r in h if f(r['ee_z_mm']) < z0 + 8]  # cube bottom within ~8 mm of the floor
    # first contiguous low segment from start
    seg = []
    for r in h:
        if f(r['ee_z_mm']) < z0 + 8: seg.append(r)
        else: break
    drag = max(math.hypot(f(r['ee_x_mm']) - e0[0], f(r['ee_y_mm']) - e0[1]) for r in seg) if seg else 0
    # placement: last 2 s before hold end, xy travel while z < z0+8
    end = [r for r in h if f(h[-1]['t_s']) - f(r['t_s']) < 3.0]
    seg2 = [r for r in end if f(r['ee_z_mm']) < z0 + 8]
    if seg2:
        a = seg2[0]; b = seg2[-1]
        slide = math.hypot(f(b['cube_x_mm']) - f(a['cube_x_mm']), f(b['cube_y_mm']) - f(a['cube_y_mm']))
        tr = f(b['t_s']) - f(a['t_s'])
    else: slide = tr = 0
    zc = sorted(f(r['ee_z_mm']) for r in h if 30 < math.hypot(f(r['cube_x_mm']) - 390, f(r['cube_y_mm']) + 3) < 90)
    print(f"{os.path.basename(p)[6:-4]} grasp z{z0:4.1f} liftoff low {f(seg[-1]['t_s'])-f(seg[0]['t_s']) if seg else 0:.2f}s drag {drag:4.1f}mm | carry z min {zc[0] if zc else float('nan'):4.1f} med {zc[len(zc)//2] if zc else float('nan'):4.1f} | place low-z {tr:.2f}s cube moved {slide:4.1f}mm")
