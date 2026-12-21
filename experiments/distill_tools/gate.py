import csv, sys, glob, os, math
def f(x):
    try: return float(x)
    except: return float('nan')
for p in sorted(glob.glob(os.path.join(sys.argv[1], 'trial_*.csv'))):
    rows = [r for r in csv.DictReader(open(p)) if r['phase'] == 'policy']
    if not rows: continue
    t0 = f(rows[0]['t_s'])
    first = [f(r['det_area']) for r in rows if f(r['t_s']) - t0 <= 1.0 and r['det_used'] == '1']
    used = [r for r in rows if r['det_used'] == '1' and r['hold'] == '0']
    if not used: continue
    ref = max([f(r['det_area']) for r in used[:20]])
    c0 = (f(used[0]['cube_x_mm']), f(used[0]['cube_y_mm']))
    res = []
    for g in (0.6, 0.75, 0.85, 0.9):
        ok = [r for r in used if f(r['det_area']) >= g * ref]
        # estimate = last accepted before first hold
        hold_t = next((f(r['t_s']) for r in rows if r['hold'] == '1'), 1e9)
        ok = [r for r in ok if f(r['t_s']) < hold_t]
        e = (f(ok[-1]['cube_x_mm']), f(ok[-1]['cube_y_mm']))
        res.append(f"g{g}:({e[0]-c0[0]:+.1f},{e[1]-c0[1]:+.1f})")
    areas = sorted(f(r['det_area']) for r in used[20:])
    print(os.path.basename(p)[6:-4], f"ref {ref:.0f} p5 {areas[len(areas)//20] if areas else 0:.0f}", ' '.join(res))
