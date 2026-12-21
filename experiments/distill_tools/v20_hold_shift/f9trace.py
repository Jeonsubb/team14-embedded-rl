import csv, sys
rows=list(csv.DictReader(open(sys.argv[1])))
t0=None; last=None
for i,r in enumerate(rows):
    if r['phase']!='policy' and r['phase']!='return': continue
    if t0 is None: t0=float(r['t_s'])
    t=float(r['t_s'])-t0
    key=(r['hold'], r['det_used'])
    if i%4==0 or key!=last:
        print(f"{t:5.2f} {r['phase'][:3]} dv{r['det_valid']} du{r['det_used']} ar{float(r['det_area'] or 0):6.2f} cube({r['cube_x_mm']:>6},{r['cube_y_mm']:>6}) ee({float(r['ee_x_mm']):6.1f},{float(r['ee_y_mm']):6.1f},{float(r['ee_z_mm']):5.1f}) jaw{float(r['q5']):5.2f} cmdjaw{float(r['cmd5']):5.2f} hold{r['hold']}")
    last=key
    if t>float(sys.argv[2]): break
