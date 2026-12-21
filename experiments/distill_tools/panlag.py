import csv, sys
def f(x):
    try: return float(x)
    except: return float('nan')
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r['phase'] == 'policy']
t0 = f(rows[0]['t_s']); a, b = float(sys.argv[2]), float(sys.argv[3])
print("  t    q0     cmd0   lag0   q1     cmd1   q2     cmd2   ee_y   ee_z  cube_y")
for i, r in enumerate(rows):
    t = f(r['t_s']) - t0
    if a <= t <= b and i % 2 == 0:
        print(f"{t:5.2f} {f(r['q0']):+.3f} {f(r['cmd0']):+.3f} {f(r['cmd0'])-f(r['q0']):+.3f} {f(r['q1']):+.3f} {f(r['cmd1']):+.3f} {f(r['q2']):+.3f} {f(r['cmd2']):+.3f} {f(r['ee_y_mm']):+6.1f} {f(r['ee_z_mm']):5.1f} {f(r['cube_y_mm']):+6.1f}")
