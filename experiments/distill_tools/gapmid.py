import csv, sys, glob, os, numpy as np
kit = sys.argv[1]; sys.path.insert(0, kit)
from kinematics import ArmKinematics
import yaml
ctrl = yaml.safe_load(open(os.path.join(kit, 'config/control.yaml')))
kin = ArmKinematics(np.array(ctrl['joint_low_rad']), np.array(ctrl['joint_high_rad']))
def f(x):
    try: return float(x)
    except: return float('nan')
for d in sys.argv[2:]:
  for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
    rows = [r for r in csv.DictReader(open(p)) if r['phase'] == 'policy']
    if not rows: continue
    t0 = f(rows[0]['t_s'])
    # true cube: last estimate from a detection with area >= 0.9*ref before any hold
    used = [r for r in rows if r['det_used'] == '1' and r['hold'] == '0']
    ref = max(f(r['det_area']) for r in used[:20])
    th = next((f(r['t_s']) for r in rows if r['hold'] == '1'), 1e9)
    good = [r for r in used if f(r['det_area']) >= 0.9 * ref and f(r['t_s']) < th]
    c = np.array([f(good[-1]['cube_x_mm']), f(good[-1]['cube_y_mm'])])
    out = []; armed = True
    for i, r in enumerate(rows):
        j = f(r['q5'])
        if j > 0.5: armed = True
        if armed and j < 0.25 and f(r['t_s']) - t0 > 2:
            armed = False
            q = np.array([f(r[f'q{k}']) for k in range(6)])
            pads = kin.jaw_pads(q)
            gm = np.asarray(pads[2]) * 1000
            ee = kin.fk(q[:5])[0] * 1000
            win = rows[i:i + 25]; jmin = min(f(w['q5']) for w in win)
            out.append(f"gap-cube({gm[0]-c[0]:+5.1f},{gm[1]-c[1]:+5.1f}) z{gm[2]:4.1f} ee-cube({ee[0]-c[0]:+5.1f},{ee[1]-c[1]:+5.1f}) {'OK' if jmin > 0.075 else 'EMPTY'}")
    print(os.path.basename(p)[6:-4], f"cube({c[0]:.0f},{c[1]:+.0f})", ' | '.join(out[:2]))
