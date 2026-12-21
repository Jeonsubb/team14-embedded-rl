import csv, sys, glob, os, numpy as np
kit = sys.argv[1]; sys.path.insert(0, kit)
import jetson_runner as jr
kin = jr.ArmKinematics(np.full(6, -10.0), np.full(6, 10.0))
for d in sys.argv[2:]:
    print('==', os.path.basename(d))
    for p in sorted(glob.glob(os.path.join(d, 'trial_*.csv'))):
        rows = [r for r in csv.DictReader(open(p)) if r['phase'] == 'policy']
        if not rows: continue
        t0 = float(rows[0]['t_s']); c0 = (float(rows[0]['cube_x_mm']), float(rows[0]['cube_y_mm']))
        side = 'R' if c0[1] <= -35 else 'M'
        i = 0; ev = []
        while i < len(rows):
            if rows[i]['hold'] == '1' and (i == 0 or rows[i-1]['hold'] != '1'):
                j = i
                while j < len(rows) and rows[j]['hold'] == '1': j += 1
                ts = float(rows[i]['t_s'])
                win = [r for r in rows[i:j] if float(r['t_s']) - ts <= 1.0]
                e = lambda r: np.array([float(r['ee_x_mm']), float(r['ee_y_mm']), float(r['ee_z_mm'])])
                e0 = e(rows[i]); e1 = e(win[-1])
                rad = (e1[:2] - e0[:2]) @ (e0[:2] / np.linalg.norm(e0[:2]))
                cz = [kin.fk(np.array([float(r['cmd%d' % k]) for k in range(5)]))[0][2] * 1000 - float(r['ee_z_mm']) for r in win]
                jaws = [float(r['q5']) for r in rows[i:j]]
                dur = float(rows[j-1]['t_s']) - ts
                end = 'drop' if j < len(rows) and float(rows[j]['q5']) < 0.075 else ('open' if j < len(rows) else 'end')
                ev.append(f"t{ts-t0:4.1f} dur{dur:4.1f}s dz1s {e1[2]-e0[2]:+5.1f} radial1s {rad:+5.1f} cmdz-act max {max(cz):+5.1f} jaw0 {jaws[0]:.2f} min {min(jaws):.2f} {end}")
                i = j
            else: i += 1
        ok = 'S' if float(rows[-1]['t_s']) - t0 < 28 else 'F'
        print(f"  {os.path.basename(p)[6:21]} {ok} {side} cube0({c0[0]:.0f},{c0[1]:+.0f}) | " + ' | '.join(ev[:3]))
