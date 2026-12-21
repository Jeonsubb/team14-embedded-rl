import csv, sys
def f(x):
    try: return float(x)
    except: return float('nan')
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r['phase'] == 'policy']
t0 = f(rows[0]['t_s']); a = float(sys.argv[2]); b = float(sys.argv[3]); step = int(sys.argv[4]) if len(sys.argv) > 4 else 1
print(" t    dv area  used  cube_x  cube_y   ee_x    ee_y   ee_z   dxy   jaw  cmdjaw hold  q1     q2     q3")
for i, r in enumerate(rows):
    t = f(r['t_s']) - t0
    if a <= t <= b and i % step == 0:
        dxy = ((f(r['ee_x_mm'])-f(r['cube_x_mm']))**2 + (f(r['ee_y_mm'])-f(r['cube_y_mm']))**2) ** 0.5
        print(f"{t:5.2f} {r['det_valid']} {f(r['det_area']):6.0f} {r['det_used']}  {f(r['cube_x_mm']):6.1f} {f(r['cube_y_mm']):+6.1f}  {f(r['ee_x_mm']):6.1f} {f(r['ee_y_mm']):+6.1f} {f(r['ee_z_mm']):6.1f} {dxy:5.1f}  {f(r['q5']):.2f}  {f(r['cmd5']):.2f}   {r['hold']}  {f(r['q1']):+.2f} {f(r['q2']):+.2f} {f(r['q3']):+.2f}")
