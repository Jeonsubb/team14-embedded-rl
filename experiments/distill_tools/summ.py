import csv, sys, math, glob, os
def f(x):
    try: return float(x)
    except: return float('nan')
for p in sorted(glob.glob(os.path.join(sys.argv[1], '*.csv'))):
    rows = list(csv.DictReader(open(p)))
    if not rows: print(os.path.basename(p), 'empty'); continue
    ph = [r['phase'] for r in rows]
    kinds = []
    for x in ph:
        if not kinds or kinds[-1] != x: kinds.append(x)
    pol = [r for r in rows if r['phase'] == 'policy']
    if not pol: print(os.path.basename(p), kinds); continue
    t0 = f(pol[0]['t_s']); t1 = f(pol[-1]['t_s'])
    c0 = (f(pol[0]['cube_x_mm']), f(pol[0]['cube_y_mm']))
    hold_t = next((f(r['t_s']) - t0 for r in pol if r['hold'] == '1'), None)
    pre = [r for r in pol if hold_t is None or f(r['t_s']) - t0 < hold_t]
    dev = max(math.hypot(f(r['cube_x_mm']) - c0[0], f(r['cube_y_mm']) - c0[1]) for r in pre)
    zmax = max(f(r['ee_z_mm']) for r in pol); zmin = min(f(r['ee_z_mm']) for r in pol)
    # closest low approach (z<25) to the current cube estimate before hold
    low = [(math.hypot(f(r['ee_x_mm']) - f(r['cube_x_mm']), f(r['ee_y_mm']) - f(r['cube_y_mm'])), f(r['t_s']) - t0, f(r['ee_z_mm'])) for r in pre if f(r['ee_z_mm']) < 25]
    lowmin = min(low) if low else None
    jmin = min(f(r['q5']) for r in pol)
    nvalid = sum(int(r['det_valid']) for r in pol); nused = sum(int(r['det_used']) for r in pol)
    ce = (f(pol[-1]['cube_x_mm']), f(pol[-1]['cube_y_mm']))
    print(f"{os.path.basename(p)[:-4]:24s} {'>'.join(kinds):28s} pol {t1-t0:5.1f}s cube0 ({c0[0]:5.1f},{c0[1]:+6.1f}) end ({ce[0]:5.1f},{ce[1]:+6.1f}) "
          f"hold {('%.1f' % hold_t) if hold_t is not None else '-':>5} predev {dev:5.1f} z[{zmin:5.1f},{zmax:5.1f}] "
          f"lowmin {('%.1fmm@%.1fs z%.0f' % lowmin) if lowmin else '-':>18} jawmin {jmin:.2f} det {nvalid}/{nused}/{len(pol)} loop {sum(f(r['loop_ms']) for r in pol)/len(pol):.0f}ms")
