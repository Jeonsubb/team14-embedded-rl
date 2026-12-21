import csv, sys, glob, os
def f(x):
    try: return float(x)
    except: return float('nan')
goal = (390.0, -3.0)
for p in sorted(glob.glob(os.path.join(sys.argv[1], 'trial_*.csv'))):
    rows = [r for r in csv.DictReader(open(p)) if r['phase'] == 'policy']
    if not rows: continue
    t0 = f(rows[0]['t_s'])
    hold = [r for r in rows if r['hold'] == '1']
    if len(hold) < 10: print(os.path.basename(p)[6:-4], 'no real hold'); continue
    th0 = f(hold[0]['t_s']) - t0; th1 = f(hold[-1]['t_s']) - t0
    print(os.path.basename(p)[6:-4], f"hold {th0:.1f}-{th1:.1f}s")
    # sample every ~0.4 s during hold and 1.5 s after
    last = -1
    for r in rows:
        t = f(r['t_s']) - t0
        if th0 <= t <= th1 + 1.5 and t - last >= 0.35:
            last = t
            dg = ((f(r['cube_x_mm']) - goal[0])**2 + (f(r['cube_y_mm']) - goal[1])**2) ** 0.5
            print(f"   t{t:5.2f} ee({f(r['ee_x_mm']):5.1f},{f(r['ee_y_mm']):+5.1f}) z{f(r['ee_z_mm']):5.1f} cube({f(r['cube_x_mm']):5.1f},{f(r['cube_y_mm']):+5.1f}) dgoal{dg:5.1f} jaw{f(r['q5']):.2f} cmdjaw{f(r['cmd5']):.2f} hold{r['hold']}")
