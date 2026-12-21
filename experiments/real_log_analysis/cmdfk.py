import csv, sys, os, numpy as np
sys.path.insert(0, '/Users/jeondonghun/embeded/team14-embedded-rl/jetson_kit_fold8')
import kinematics as K
kin = K.ArmKinematics(np.full(6, -3.2), np.full(6, 3.2))
def f(x):
    try: return float(x)
    except: return float('nan')
d = sys.argv[1]; t_from = float(sys.argv[2])
for name in sys.argv[3:]:
    rows = [r for r in csv.DictReader(open(os.path.join(d, 'trial_' + name + '.csv'))) if r['phase'] == 'policy']
    t0 = f(rows[0]['t_s']); print('==', name); last = -9
    for r in rows:
        t = f(r['t_s']) - t0
        if t < t_from or t - last < 0.4: continue
        last = t
        q = np.array([f(r[f'q{i}']) for i in range(5)]); c = np.array([f(r[f'cmd{i}']) for i in range(5)])
        ea = kin.fk(q)[0] * 1000; ec = kin.fk(c)[0] * 1000
        pa = np.degrees(np.arcsin(-kin.fk(q)[1][2])); pc = np.degrees(np.arcsin(-kin.fk(c)[1][2]))
        print(f" t{t:5.1f} act({ea[0]:5.1f},{ea[1]:+6.1f},{ea[2]:5.1f}) p{pa:4.0f}  cmd({ec[0]:5.1f},{ec[1]:+6.1f},{ec[2]:5.1f}) p{pc:4.0f}  dq {np.round(c-q,3)} q5 {f(r['q5']):.2f}/{f(r['cmd5']):.2f}")
