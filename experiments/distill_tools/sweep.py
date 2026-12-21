import csv, sys, glob, os, numpy as np
kit = sys.argv[1]; sys.path.insert(0, kit)
from kinematics import ArmKinematics
import yaml
c = yaml.safe_load(open(os.path.join(kit, 'config/control.yaml')))
kin = ArmKinematics(np.array(c['joint_low_rad']), np.array(c['joint_high_rad']))
def f(x):
    try: return float(x)
    except: return float('nan')
for d in sys.argv[2:]:
  for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
    rows = [r for r in csv.DictReader(open(p)) if r['phase'] == 'policy']
    if not rows: continue
    t0 = f(rows[0]['t_s'])
    cube = None; lat = []; opened = False
    for r in rows:
        if r['hold'] == '1': break
        q = np.array([f(r[f'q{k}']) for k in range(6)])
        if f(r['q5']) > 0.6: opened = True
        if not opened: continue
        if f(r['q5']) < 0.45: break  # closing started
        cb = np.array([f(r['cube_x_mm']), f(r['cube_y_mm'])])
        _, _, gm, _ = kin.jaw_pads(q); gm = np.asarray(gm) * 1000
        ee, app, cls, _ = kin.fk(q[:5])
        if gm[2] < 75 and np.hypot(*(gm[:2] - cb)) < 60:
            cl = np.asarray(cls)[:2]; cl = cl / (np.linalg.norm(cl) + 1e-9)
            lat.append((f(r['t_s']) - t0, gm[2], float((gm[:2] - cb) @ cl), gm[1] - cb[1]))
    if not lat: print(os.path.basename(p)[:-4], 'no descent'); continue
    a = np.array(lat)
    i_max = int(np.argmax(np.abs(a[:, 3])))
    # max lateral speed while z<45
    low = a[a[:, 1] < 45]
    sp = np.max(np.abs(np.diff(low[:, 3])) / np.maximum(np.diff(low[:, 0]), 1e-3)) if len(low) > 2 else 0
    print(f"{os.path.basename(p)[6:-4]:16s} cube({cb[0]:.0f},{cb[1]:+.0f}) gap-cube y range [{a[:,3].min():+5.1f},{a[:,3].max():+5.1f}] mm  "
          f"largest at z{a[i_max,1]:4.0f}  y-speed below 45mm {sp:5.0f} mm/s  last y {a[-1,3]:+5.1f} z{a[-1,1]:4.0f}")
