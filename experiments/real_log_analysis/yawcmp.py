import csv, sys, os, glob, math
def f(x):
    try: return float(x)
    except: return float('nan')
yaw = {}
for line in open(sys.argv[2]):
    p = line.split()
    yaw[p[0]] = float(p[p.index('yaw_img') + 1])
for p in sorted(glob.glob(os.path.join(sys.argv[1], 'trial_*.csv'))):
    name = os.path.basename(p)[:-4]
    rows = [r for r in csv.DictReader(open(p)) if r['phase'] == 'policy']
    t0 = f(rows[0]['t_s']); T = [f(r['t_s']) - t0 for r in rows]
    q5 = [f(r['q5']) for r in rows]; c5 = [f(r['cmd5']) for r in rows]; z = [f(r['ee_z_mm']) for r in rows]
    # close/open cycles of the command
    cyc = []; st = 'open'
    for i in range(len(rows)):
        if st == 'open' and c5[i] < 0.30: st = 'closed'; cyc.append(('C', round(T[i], 1), round(z[i])))
        elif st == 'closed' and c5[i] > 0.45: st = 'open'; cyc.append(('O', round(T[i], 1), round(z[i])))
    hold = [i for i in range(len(rows)) if rows[i]['hold'] == '1']
    th = T[hold[0]] if hold else None
    # time from first close command until EE z exceeds close z + 15 mm
    ic = next((i for i in range(len(rows)) if c5[i] < 0.30), None)
    tl = None
    if ic is not None:
        zc = z[ic]
        il = next((i for i in range(ic, len(rows)) if z[i] > zc + 15), None)
        tl = T[il] - T[ic] if il is not None else None
    jaw_at = min(q5[ic:ic + 20]) if ic is not None else None
    print(f"{name[6:]} yaw{yaw.get(name, float('nan')):+5.0f} pol{T[-1]:5.1f}s close@{T[ic]:4.1f} jaw{jaw_at:.2f} lift15 {('%.1f' % tl) if tl else '-':>4}s cycles {' '.join(f'{a}{b}' for a, b, _ in cyc)}")
