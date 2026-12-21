import csv, sys, glob, os
def f(x):
    try: return float(x)
    except: return float('nan')
for p in sorted(glob.glob(os.path.join(sys.argv[1], 'trial_*.csv'))):
    rows = [r for r in csv.DictReader(open(p)) if r['phase'] == 'policy']
    if not rows: continue
    t0 = f(rows[0]['t_s']); c0 = (f(rows[0]['cube_x_mm']), f(rows[0]['cube_y_mm']))
    out = []; armed = True
    for i, r in enumerate(rows):
        j = f(r['q5'])
        if j > 0.5: armed = True
        if armed and j < 0.30:
            armed = False
            # pre-close estimate = estimate 1 s before
            k = max(0, i - 20); pre = rows[k]
            win = rows[i:i + 25]
            jmin = min(f(w['q5']) for w in win)
            # first sample where jaw stops (min over next 0.6 s)
            out.append(f"t{f(r['t_s'])-t0:4.1f} ee({f(r['ee_x_mm']):5.1f},{f(r['ee_y_mm']):+5.1f},z{f(r['ee_z_mm']):4.1f}) est({f(r['cube_x_mm']):5.1f},{f(r['cube_y_mm']):+5.1f}) "
                       f"d({f(r['ee_x_mm'])-f(r['cube_x_mm']):+4.1f},{f(r['ee_y_mm'])-f(r['cube_y_mm']):+4.1f}) jmin{jmin:.2f}{' OK' if jmin > 0.08 else ' EMPTY'}")
    print(os.path.basename(p)[6:-4], f"cube0({c0[0]:.0f},{c0[1]:+.0f})", ' | '.join(out[:3]))
