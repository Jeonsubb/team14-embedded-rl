import csv, sys, os
def f(x):
    try: return float(x)
    except: return float('nan')
d = sys.argv[1]
for name in sys.argv[2:]:
    rows = [r for r in csv.DictReader(open(os.path.join(d, 'trial_' + name + '.csv'))) if r['phase'] == 'policy']
    t0 = f(rows[0]['t_s']); print('==', name)
    last = -9
    for r in rows:
        t = f(r['t_s']) - t0
        if t < 8 or t - last < 0.5: continue
        last = t
        print(f" t{t:5.1f} ee({f(r['ee_x_mm']):5.1f},{f(r['ee_y_mm']):+6.1f},{f(r['ee_z_mm']):5.1f}) cube({f(r['cube_x_mm']):5.1f},{f(r['cube_y_mm']):+6.1f}) q5 {f(r['q5']):.2f} cmd5 {f(r['cmd5']):.2f} q3 {f(r['q3']):.2f} hold {r['hold']} det {r['det_valid']}")
